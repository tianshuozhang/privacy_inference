// ops/backends/ot/softmax_ot.cpp —— Softmax-OT 后端实现（exp 幂级数 + Newton 除法 M3 版）
// （development-plan.md §6.4-1；协议/系数/定点管线推导见 softmax_ot.h 头注）
#include "ops/backends/ot/softmax_ot.h"

#include <cstring>
#include <utility>
#include <vector>

#include "registry/backend.h"  // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "runtime/channel.h"
#include "share/arithmetic.h"
#include "share/triple.h"
#include "share/truncation.h"
#include "utils/secure_wipe.h"
#define SCL_TRYN2(decl, expr) auto scl_try_result_2_ = (expr); if (scl_try_result_2_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_2_.error()); } decl = std::move(scl_try_result_2_).value()
#define SCL_TRYN3(decl, expr) auto scl_try_result_3_ = (expr); if (scl_try_result_3_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_3_.error()); } decl = std::move(scl_try_result_3_).value()
#define SCL_TRYN4(decl, expr) auto scl_try_result_4_ = (expr); if (scl_try_result_4_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_4_.error()); } decl = std::move(scl_try_result_4_).value()
#define SCL_TRYN5(decl, expr) auto scl_try_result_5_ = (expr); if (scl_try_result_5_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_5_.error()); } decl = std::move(scl_try_result_5_).value()


namespace sharea::ops::backends {

namespace {

// ---- 管线常量（头注推导的量化落地；Python 拟合值见 softmax_ot.h 系数表） ----

// 内部精度位 SS = 26（exp/Newton 的 scale）。
constexpr unsigned kSmScaleH = 26;

// 输入/输出 scale s = 14。
constexpr unsigned kSmScaleIn = 14;

// exp 幂级数项数（8 项 = k=0..8；Horner 8 次乘法）。
constexpr int kSmExpTerms = 8;

// Newton 轮数。
constexpr int kSmNewtonRounds = 4;

// exp 级数系数 c_k = 1/k!（scale 26 量化；头注系数表）。
constexpr std::int64_t kSmExpCoefs[9] = {
    67108864, 67108864, 33554432, 11184811, 2796203,
    559241,   93207,    13315,    1664,
};

// Newton 初值分子常数（n 参数化——头注 z0(n) 推导）：
//   z0(n) = 2/(n·e^{−1} + n·e^{0.8}) = kSmZ0Num / n
//   kSmZ0Num = round(2·2^26/(e^{−1} + e^{0.8})) = 51753171（scale 26 量化）
// bind 时按 m_n 运行时计算 z0 = round(kSmZ0Num/n)（n=8 得 6469146 = 旧
// n=8 定标常数——数值口径完全兼容）。z0 是公开值（无 CT 约束；bind 分支
// 仅依赖公开参数 n，SCL_CT_PUB 语义）。
constexpr std::uint64_t kSmZ0Num = 51753171ull;

// 输出重缩放截断量：e(scale 26)·r(scale 26) = scale 52 → 输出 scale 14（截 38）。
// M3 复核修正：原 12 按"e·r scale 26"错算（e、r 各持 scale 26，积 scale 52；
// 截 52−14=38 才得 scale 14——测试解码 z/2^14 才正确）。
constexpr unsigned kSmOutTrunc = 2 * kSmScaleH - kSmScaleIn;

// Beaver 乘法总批数/元素：8（exp）+ 8（Newton 4 轮 × 2）+ 1（输出 z_i）= 17。
constexpr int kSmMulBatches = kSmExpTerms + 2 * kSmNewtonRounds + 1;

// 序列化：uint64 数组 -> 字节 Buffer（小端平台；与 matmul_ot.cpp 同注记）。
Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

// 反序列化：长度校验 + 拷出（失败 true/false，调用方转 kChannelClosed）。
bool from_bytes(const Buffer& buf, std::uint64_t* out, std::size_t n) {
  if (buf.size() != n * sizeof(std::uint64_t)) {
    return false;
  }
  std::memcpy(out, buf.data(), n * sizeof(std::uint64_t));
  return true;
}

// ---- 逐元素 Beaver 乘法批（与 gelu_ot.cpp 同协议；独立副本——避免跨后端
//      TU 的内部链接函数共享依赖）----
Status beaver_mul_batch(IChannel& ch, const std::uint64_t* x, const std::uint64_t* y,
                        const std::uint64_t* a, const std::uint64_t* b,
                        const std::uint64_t* c, bool is_p0, std::uint64_t* z,
                        std::size_t n) {
  SecretVec e(n), f(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕（development-plan §2.1）。
    e[i] = x[i] - a[i];
    f[i] = y[i] - b[i];
  }
  ch.send(to_bytes(e.data(), n));
  ch.send(to_bytes(f.data(), n));
  Result<Buffer> pe = ch.recv();
  if (pe.is_err()) {
    return Status::err(pe.error());
  }
  Result<Buffer> pf = ch.recv();
  if (pf.is_err()) {
    return Status::err(pf.error());
  }
  SecretVec e_peer(n), f_peer(n);
  if (!from_bytes(pe.value(), e_peer.data(), n) ||
      !from_bytes(pf.value(), f_peer.data(), n)) {
    // 长度是公开元数据（§4.8）。
    return Status::err(
        {SclErrorCode::kChannelClosed, "softmax-ot online: beaver frame mismatch"});
  }
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构），有意环绕。
    e[i] += e_peer[i];
    f[i] += f_peer[i];
  }
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘加（Beaver 重整），有意环绕。
    std::uint64_t acc = c[i];
    acc += e[i] * y[i];
    acc += f[i] * x[i];
    if (is_p0) {
      // SCL_WRAPAROUND: 环减法（公开积份额化归 P0），有意环绕。
      acc -= e[i] * f[i];
    }
    z[i] = acc;
  }
  return Status::ok();
}

}  // namespace

Status SoftmaxOtBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "softmax-ot bind: null params"});
  }
  const auto* p = static_cast<const std::uint32_t*>(params);
  if (*p == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "softmax-ot bind: zero n"});
  }
  m_n = *p;
  // z0(n) = round(kSmZ0Num/n)（bind 时已知 n——n 域推导见头注；n ≥ 1 时
  // z0 ≤ 0.77·2^26、d_hi·z0 ≤ 1.72 < 2 域边界不变，n 无上限约束。
  // round（非 floor/ceil）：n=8 得 6469146 = 旧 n=8 定标常数——数值口径
  // 完全兼容，既有 n=8 回归零漂移）。
  m_z0 = (kSmZ0Num + m_n / 2) / m_n;
  return Status::ok();
}

Status SoftmaxOtBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_n == 0) {
    return Status::err({SclErrorCode::kUnsupported, "softmax-ot offline: not bound"});
  }
  m_scale = ctx.scale();
  // 池预检（延迟语义同 matmul-ot）。
  (void)pool.stock(sharea::share::triple_material_type(), sharea::share::triple_shape(m_n));
  return Status::ok();
}

Result<std::vector<Share>> SoftmaxOtBackend::online(PartyCtx& ctx, const InputArg* args,
                                                    std::size_t n) {
  if (m_n == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "softmax-ot online: not bound"});
  }
  if (n != 1 || args == nullptr || args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "softmax-ot online: expects 1 kShare input"});
  }
  if (ctx.scale() != kSmScaleIn) {
    // 输入 scale 契约（头注定点管线按 s=14 记账）。
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "softmax-ot online: scale must be 14 (M3 contract)"});
  }
  // VerifySession 入口钩位（M4 注入点；错误透传）。
  Status vb = m_verify.begin_online(ctx);
  if (vb.is_err()) {
    return Result<std::vector<Share>>::err(vb.error());
  }

  SCL_TRY(auto x_share, args[0].share.as_z64_plain());
  const std::size_t ne = m_n;
  const bool is_p0 = (ctx.party_id() == 0);
  IChannel& ch = ctx.channel();

  // ---- 物料 acquire：triple 17 批（acquire 顺序 = 消费顺序）----
  // 批序：1..8（exp Horner）；9..16（Newton 4 轮 × 2）；17（输出 z_i）。
  std::vector<MaterialHandle> triples;
  triples.reserve(kSmMulBatches);
  for (int t = 0; t < kSmMulBatches; ++t) {
    auto tri = ctx.pool().acquire(sharea::share::triple_material_type(),
                                  sharea::share::triple_shape(ne));
    if (tri.is_err()) {
      return Result<std::vector<Share>>::err(tri.error());
    }
    triples.push_back(std::move(tri.value()));
  }
  const auto triple_span = [&triples, ne](std::size_t idx) {
    const SecretVec& d = triples[idx].data;
    struct Sp {
      const std::uint64_t* a;
      const std::uint64_t* b;
      const std::uint64_t* c;
    } sp{d.data(), d.data() + ne, d.data() + 2 * ne};
    return sp;
  };

  // 中间量（SecretVec：秘密份额，§4.2）：
  SecretVec acc(ne);  // exp Horner 累加器（scale 26）
  SecretVec d_sum(ne); // Newton 分母 d（scale 26；逐元素本方份额）

  // ---- 阶段 A：exp 幂级数 Horner（8 次 Beaver + trunc s=14）----
  // acc = c_8；acc = trunc(acc·x, 14) + c_k（k = 7..0）。
  {
    for (std::size_t i = 0; i < ne; ++i) {
      // 公开常数 c_8 只由 P0 全量承担（双方各加 = 2c_8——M3 复核同型 bug）。
      acc[i] = is_p0 ? static_cast<std::uint64_t>(kSmExpCoefs[kSmExpTerms]) : 0ull;
    }
    for (int k = kSmExpTerms - 1; k >= 0; --k) {
      const auto sp = triple_span(static_cast<std::size_t>(kSmExpTerms - 1 - k));
      SecretVec raw(ne);
      Status s = beaver_mul_batch(ch, acc.data(), x_share.data(), sp.a, sp.b, sp.c,
                                   is_p0, raw.data(), ne);
      if (s.is_err()) {
        return Result<std::vector<Share>>::err(s.error());
      }
      // trunc 14（乘积 scale 26+14 = 40 → scale 26）。
      AdditiveShareZ64Plain raw_share(std::move(raw));
      SCL_TRYN2(auto tres, sharea::share::trunc_share(raw_share, kSmScaleIn, ctx.party(),
                                                 ctx.pool()));
      const std::uint64_t ck_u = static_cast<std::uint64_t>(kSmExpCoefs[k]);
      for (std::size_t i = 0; i < ne; ++i) {
        // SCL_WRAPAROUND: 环加法（Horner 递推），有意环绕。
        // c_k 公开常数只由 P0 全量加一次（同型修复）。
        acc[i] = (is_p0 ? ck_u : 0ull) + tres[i];
      }
    }
  }

  // ---- 阶段 B：d = Σ_j e_j（本地环加——同列求和是**公开结构**的线性聚合：
  //      逐元素份额对全部 j 求和得 Σ份额（无交互））----
  // 注：softmax 的分母是行内全列求和；一次 online = 一个 token 的 n 元素——
  // d_i（每个 i 相同）= Σ_j acc[j]。
  {
    std::uint64_t dloc = 0;
    for (std::size_t j = 0; j < ne; ++j) {
      // SCL_WRAPAROUND: 环加法（行和），有意环绕。
      dloc += acc[j];
    }
    for (std::size_t i = 0; i < ne; ++i) {
      d_sum[i] = dloc;
    }
  }

  // ---- 阶段 C：Newton 4 轮（r ← r·(2 − d·r)；每轮 2 次 Beaver + 2 次 trunc 26）----
  {
    // r 初值 z0(n)（scale 26 公开常数——bind 时按 n 参数化计算，本地公开
    // 常数，free；公开常数份额化只由 P0 承担——同型修复）。
    SecretVec r(ne);
    for (std::size_t i = 0; i < ne; ++i) {
      r[i] = is_p0 ? m_z0 : 0ull;
    }
    const std::uint64_t k_two26 = std::uint64_t(2) << kSmScaleH;  // 2·2^26（环表示）
    for (int round = 0; round < kSmNewtonRounds; ++round) {
      // dz = trunc(d·r, 26)（Beaver 批 9+2·round）。
      const auto sp_dz = triple_span(static_cast<std::size_t>(kSmExpTerms + 2 * round));
      SecretVec raw_dz(ne);
      Status s1 = beaver_mul_batch(ch, d_sum.data(), r.data(), sp_dz.a, sp_dz.b,
                                    sp_dz.c, is_p0, raw_dz.data(), ne);
      if (s1.is_err()) {
        return Result<std::vector<Share>>::err(s1.error());
      }
      AdditiveShareZ64Plain raw_dz_share(std::move(raw_dz));
      SCL_TRYN3(auto dz, sharea::share::trunc_share(raw_dz_share, kSmScaleH, ctx.party(),
                                               ctx.pool()));
      // t = 2·2^26 − dz（本地环减——(2 − d·r) 的环表示；补码环绕语义正确；
      // 公开常数 2·2^26 只由 P0 承担——同型修复）。
      SecretVec t(ne);
      for (std::size_t i = 0; i < ne; ++i) {
        // SCL_WRAPAROUND: 环减法（Newton 因子），有意环绕。
        t[i] = (is_p0 ? k_two26 : 0ull) - dz[i];
      }
      // r ← trunc(r·t, 26)（Beaver 批 10+2·round）。
      const auto sp_rt = triple_span(static_cast<std::size_t>(kSmExpTerms + 2 * round + 1));
      SecretVec raw_rt(ne);
      Status s2 = beaver_mul_batch(ch, r.data(), t.data(), sp_rt.a, sp_rt.b, sp_rt.c,
                                   is_p0, raw_rt.data(), ne);
      if (s2.is_err()) {
        return Result<std::vector<Share>>::err(s2.error());
      }
      AdditiveShareZ64Plain raw_rt_share(std::move(raw_rt));
      SCL_TRYN4(auto r_next, sharea::share::trunc_share(raw_rt_share, kSmScaleH, ctx.party(),
                                                   ctx.pool()));
      for (std::size_t i = 0; i < ne; ++i) {
        r[i] = r_next[i];
      }
    }
    // ---- 阶段 D：z_i = trunc(e_i·r, 12)（输出重缩放 26 → 14；Beaver 批 17）----
    const auto sp_z = triple_span(kSmMulBatches - 1);
    SecretVec raw_z(ne);
    Status s3 = beaver_mul_batch(ch, acc.data(), r.data(), sp_z.a, sp_z.b, sp_z.c,
                                 is_p0, raw_z.data(), ne);
    if (s3.is_err()) {
      return Result<std::vector<Share>>::err(s3.error());
    }
    AdditiveShareZ64Plain raw_z_share(std::move(raw_z));
    SCL_TRYN5(auto z, sharea::share::trunc_share(raw_z_share, kSmOutTrunc, ctx.party(),
                                            ctx.pool()));
    // VerifySession 出口钩位（M4 注入点；错误透传）。
    Status vf = m_verify.finish_online(ctx);
    if (vf.is_err()) {
      return Result<std::vector<Share>>::err(vf.error());
    }
    std::vector<Share> out;
    out.reserve(1);
    out.push_back(Share(std::move(z)));
    return Result<std::vector<Share>>::ok(std::move(out));
  }
}

BackendMeta SoftmaxOtBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"softmax", "ot"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。数据源：
  // benchmarks/results/bench_transformer.json（softmax ot n=8 声明域口径：
  // online_bytes=6528, online_ns=234353；n=768 超域见 transformer_comparison.md 注 a）。
  // comm_online：每元素 6528/8 = 816 B ÷ 基线 32 B/元素（matmul-ot 64³）= 25.5。
  // lat_online：234353 ns ÷ 基准 345150 ns ≈ 0.68（声明域 n=8 口径；n=768
  // 同量级 453 µs 但精度超域不计入）。
  m.cost.comm_online = 25.5;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 0.68;
  m.cost.lat_offline = 0.0;   // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7：SCL_REGISTER_BACKEND 只在 .cpp）----
SCL_REGISTER_BACKEND("softmax", "ot", ::sharea::ops::backends::SoftmaxOtBackend)
