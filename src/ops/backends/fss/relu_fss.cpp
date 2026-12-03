// ops/backends/fss/relu_fss.cpp —— ReLU-FSS 后端实现（DCF + Beaver 组合）
// （development-plan.md §6.1-7；协议/证明见 relu_fss.h 头注）
#include "ops/backends/fss/relu_fss.h"

#include <cstring>
#include <utility>
#include <vector>

#include "crypto/fss/dcf.h"
#include "registry/backend.h"  // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "runtime/channel.h"
#include "share/triple.h"

namespace sharea::ops::backends {

namespace {

// 序列化/反序列化（同 matmul_ot.cpp 注记：小端平台）。
Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

bool from_bytes(const Buffer& buf, std::uint64_t* out, std::size_t n) {
  if (buf.size() != n * sizeof(std::uint64_t)) {
    return false;
  }
  std::memcpy(out, buf.data(), n * sizeof(std::uint64_t));
  return true;
}

// ReLU 物料布局偏移（share/triple.h relu_material_shape 的消费侧镜像；
// 生成侧：ops/backends/fss/material_gen.cpp 的 make_relu_material_pair；
// 布局：[R(n); r(n); A(n); B(n); C(n); keyP0(n×2key_words); keyP1(n×2key_words)]）。
struct ReluLayout {
  std::size_t n;
  std::size_t key_words;
  std::size_t base_r;
  std::size_t base_wrap;
  std::size_t base_a;
  std::size_t base_b;
  std::size_t base_c;
  std::size_t base_key0;
  std::size_t base_key1;
  std::size_t total;

  explicit ReluLayout(std::size_t n_)
      : n(n_),
        key_words(sharea::crypto::fss::dcf_key_words()),
        base_r(0),
        base_wrap(n_),
        base_a(2 * n_),
        base_b(3 * n_),
        base_c(4 * n_),
        base_key0(5 * n_),
        base_key1(5 * n_ + n_ * 2 * key_words),
        total(5 * n_ + 2 * (n_ * 2 * key_words)) {}
};

}  // namespace

Status ReluFssBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "relu-fss bind: null params"});
  }
  const auto* n = static_cast<const std::uint32_t*>(params);
  if (*n == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "relu-fss bind: zero n"});
  }
  m_n = *n;
  return Status::ok();
}

Status ReluFssBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_n == 0) {
    return Status::err({SclErrorCode::kUnsupported, "relu-fss offline: not bound"});
  }
  m_scale = ctx.scale();
  // 池预检（延迟语义同 matmul-ot）：dealer 物料（make_relu_material_pair 产物）
  // 已由 sim/部署侧入池；shape 与 ReluLayout::total 一致。
  const ReluLayout layout(m_n);
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(layout.total);
  sh.ndim = 1;
  (void)pool.stock(sharea::share::triple_material_type(), sh);
  return Status::ok();
}

Result<std::vector<Share>> ReluFssBackend::online(PartyCtx& ctx, const InputArg* args,
                                                  std::size_t n) {
  if (m_n == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "relu-fss online: not bound"});
  }
  if (n != 1 || args == nullptr || args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "relu-fss online: expects 1 kShare input"});
  }
  // SCL_TRY 解包（本函数 2 处 Result 解包；宏展开的 scl_try_result_ 同名
  // 重定义——第 2 处手动解包（truncation.cpp 同模式）。
  SCL_TRY(auto x_share, args[0].share.as_z64_plain());
  const std::size_t ne = m_n;  // 元素数
  const ReluLayout layout(ne);

  // ---- 1) 物料：R/r/A/B/C/key（单份关联物料一次 acquire）----
  Shape mat_shape;
  mat_shape.dims[0] = static_cast<std::uint32_t>(layout.total);
  mat_shape.ndim = 1;
  auto material = ctx.pool().acquire(sharea::share::triple_material_type(), mat_shape);
  if (material.is_err()) {
    return Result<std::vector<Share>>::err(material.error());
  }
  const SecretVec& mat = material.value().data;

  // ---- 2) w_i = <x>_i + <R>_i；互发 → w 公开（一次一密掩码）----
  std::vector<std::uint64_t> w_local(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕（development-plan §2.1）。
    w_local[i] = x_share[i] + mat[layout.base_r + i];
  }
  IChannel& ch = ctx.channel();
  ch.send(to_bytes(w_local.data(), ne));
  Result<Buffer> peer = ch.recv();
  if (peer.is_err()) {
    return Result<std::vector<Share>>::err(peer.error());
  }
  std::vector<std::uint64_t> w(ne);
  if (!from_bytes(peer.value(), w.data(), ne)) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kChannelClosed, "relu-fss online: w frame size mismatch"});
  }
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构 w = x_u + R），有意环绕。
    w[i] += w_local[i];
  }

  // ---- 3) DReLU 指示 d 的份额（核心公式：d = [w<α1] − [w<α2] + r；头注证明）----
  // DCF eval（M2-6.3-9 性能优化：零拷贝字视图 + par_for 并行）：
  // 本方 key（layout.base_key_我方；P0 用 key0 段（e1_0/e2_0），
  // P1 用 key1 段）。key 段内布局：每组 2 个 key 连排 [key1(α1=R+2^63);
  // key2(α2=R)]（生成侧 make_relu_material_pair 同布局）。
  // 零拷贝：dcf_eval_words 直接读物料缓冲区内的 key 段（无需 DcfKey 构造
  // ——M1 逐元素 SecretVec 深拷贝瓶颈消除）；par_for 并行各元素（同层内
  // 元素独立——160 核线性扩展）。
  const bool is_p0 = (ctx.party_id() == 0);
  const std::size_t key_base = is_p0 ? layout.base_key0 : layout.base_key1;
  std::vector<std::uint64_t> d_share(ne);
  {
    // par_for 上下文：批量 DCF eval 所需的指针/参数。
    struct BatchCtx {
      const std::uint64_t* mat_data;
      std::size_t key_base;
      std::size_t key_words;
      const std::uint64_t* w;
      std::uint64_t* d_share;
      const std::uint64_t* wrap_data;
      bool is_p0;
    };
    BatchCtx bctx{mat.data(), key_base, layout.key_words, w.data(),
                  d_share.data(), mat.data() + layout.base_wrap, is_p0};
    auto batch_fn = [](void* bctx_ptr, std::size_t begin, std::size_t end,
                       sharea::crypto::prg::Prg&) {
      const auto* bc = static_cast<BatchCtx*>(bctx_ptr);
      for (std::size_t i = begin; i < end; ++i) {
        const std::uint64_t* k1_words = bc->mat_data + bc->key_base + i * 2 * bc->key_words;
        const std::uint64_t* k2_words = k1_words + bc->key_words;
        const std::uint64_t e1 = sharea::crypto::fss::dcf_eval_words(k1_words, bc->w[i]);
        const std::uint64_t e2 = sharea::crypto::fss::dcf_eval_words(k2_words, bc->w[i]);
        if (bc->is_p0) {
          bc->d_share[i] = e1 - e2 + bc->wrap_data[i];
        } else {
          bc->d_share[i] = (0 - e1) + e2 + bc->wrap_data[i];
        }
      }
    };
    ctx.party().pool().par_for(ne, batch_fn, &bctx);
  }

  // ---- 4) y = x·d（逐元素 Beaver：e = x−A、f = d−B 公开交换）----
  std::vector<std::uint64_t> e_pub(ne);
  std::vector<std::uint64_t> f_pub(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    e_pub[i] = x_share[i] - mat[layout.base_a + i];
    f_pub[i] = d_share[i] - mat[layout.base_b + i];
  }
  ch.send(to_bytes(e_pub.data(), ne));
  ch.send(to_bytes(f_pub.data(), ne));
  Result<Buffer> pe1 = ch.recv();
  if (pe1.is_err()) {
    return Result<std::vector<Share>>::err(pe1.error());
  }
  Result<Buffer> pe2 = ch.recv();
  if (pe2.is_err()) {
    return Result<std::vector<Share>>::err(pe2.error());
  }
  std::vector<std::uint64_t> e_peer(ne);
  std::vector<std::uint64_t> f_peer(ne);
  if (!from_bytes(pe1.value(), e_peer.data(), ne) ||
      !from_bytes(pe2.value(), f_peer.data(), ne)) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kChannelClosed, "relu-fss online: beaver frame size mismatch"});
  }
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构 e = x−A、f = d−B），有意环绕。
    e_pub[i] += e_peer[i];
    f_pub[i] += f_peer[i];
  }

  // <y>_i = <C>_i + e·<d>_i + f·<x>_i − i·e·f（Beaver；x、d 均为本方份额）。
  SecretVec y(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环乘加（Beaver 重整），有意环绕。
    std::uint64_t acc = mat[layout.base_c + i];
    acc += e_pub[i] * d_share[i];
    acc += f_pub[i] * x_share[i];
    if (is_p0) {
      // SCL_WRAPAROUND: 环减法（公开积份额化归 P0），有意环绕。
      acc -= e_pub[i] * f_pub[i];
    }
    y[i] = acc;
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(y))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

BackendMeta ReluFssBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"relu", "fss"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。数据源：
  // benchmarks/results/relu_ncs_optimized.txt（relu fss n=1000：online 3225031 ns,
  // online_bytes=48000；M2-6.3-9 零拷贝+并行版；NCS aarch64）。
  // comm_online：每元素 48000/1000 = 48 B ÷ 基线 32 B/元素（matmul-ot 64³）
  // = 1.5（w 帧 16 B + e/f 双帧 32 B/元素双向）。
  // lat_online：3225031 ns ÷ 基准 345150 ns（matmul-ot 64³ online）≈ 9.34
  // （DCF 逐 key 树遍历主导；n=10^6 全量 1.88s 见 PROGRESS.md M2 记录）。
  m.cost.comm_online = 1.5;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 9.34;
  m.cost.lat_offline = 0.0;  // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7：SCL_REGISTER_BACKEND 只在 .cpp）----
SCL_REGISTER_BACKEND("relu", "fss", ::sharea::ops::backends::ReluFssBackend)
