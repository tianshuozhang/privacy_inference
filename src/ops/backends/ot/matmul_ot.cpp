// ops/backends/ot/matmul_ot.cpp —— MatMul-OT 后端实现（Beaver triple M1 版）
// （development-plan.md §6.1-7；协议/头注见 matmul_ot.h）
#include "ops/backends/ot/matmul_ot.h"

#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "ops/matmul/matmul.h"  // MatMulShape（bind 的 params 类型）
#include "registry/backend.h"   // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "runtime/channel.h"
#include "share/triple.h"

namespace sharea::ops::backends {

namespace {

// 序列化：uint64 数组 -> 字节 Buffer（小端平台；与 truncation.cpp 同注记）。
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

}  // namespace

Status MatMulOtBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "matmul-ot bind: null params"});
  }
  const auto* shape = static_cast<const MatMulShape*>(params);
  if (shape->M == 0 || shape->K == 0 || shape->N == 0) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "matmul-ot bind: zero dimension"});
  }
  m_m = shape->M;
  m_k = shape->K;
  m_n = shape->N;
  return Status::ok();
}

Status MatMulOtBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_m == 0) {
    return Status::err({SclErrorCode::kUnsupported, "matmul-ot offline: not bound"});
  }
  m_scale = ctx.scale();
  // 池预检（公开元数据）：dealer 物料已入池（sim/部署侧编排）；不足不在此
  // 报错——online 首报 kMaterialShortage（offline 与入池次序由部署方编排）。
  (void)pool.stock(sharea::share::triple_material_type(),
                   sharea::share::triple_matmul_shape(m_m, m_k, m_n));
  return Status::ok();
}

Result<std::vector<Share>> MatMulOtBackend::online(PartyCtx& ctx, const InputArg* args,
                                                   std::size_t n) {
  if (m_m == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "matmul-ot online: not bound"});
  }
  if (n != 2 || args == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "matmul-ot online: expects 2 inputs"});
  }
  const std::size_t mk = static_cast<std::size_t>(m_m) * m_k;
  const std::size_t kn = static_cast<std::size_t>(m_k) * m_n;
  const std::size_t mn = static_cast<std::size_t>(m_m) * m_n;

  // ---- 输入形态展开（分支于公开元数据 kind/角色，SCL_CT_PUB）----
  // x：必须 kShare（M1 契约；壳已校验长度 M*K）。
  if (args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "matmul-ot online: x must be kShare"});
  }
  // SCL_TRY 解包（本函数共 3 处 Result 解包；宏展开的 scl_try_result_ 同名
  // 重定义——第 2/3 处手动解包（truncation.cpp 同模式：is_err -> return err 透传）。
  SCL_TRY(auto x_share, args[0].share.as_z64_plain());

  // W：kShare（双方份额）或 kLocalPlain（server 明文：份额化视角
  // <W>_server = W、<W>_client = 0——W 明文绝不上信道）。
  // 持有方式：heap 持有（unique_ptr）统一两种形态的消费指针（栈上解包变量
  // 出 if 作用域即亡；online 允许适度放宽——§7.3 M1 参考实现；物料 acquire
  // 在下方统一收口：缓冲预备的结构要求不受影响）。
  std::unique_ptr<AdditiveShareZ64Plain> w_share;
  const std::uint64_t* w_this = nullptr;  // 本方 W 消费指针（份额或明文）
  if (args[1].kind == InputKind::kShare) {
    auto ws = args[1].share.as_z64_plain();
    if (ws.is_err()) {
      return Result<std::vector<Share>>::err(ws.error());
    }
    w_share = std::make_unique<AdditiveShareZ64Plain>(std::move(ws.value()));
    w_this = w_share->data();
  } else if (args[1].kind == InputKind::kLocalPlain) {
    if (!ctx.is_server()) {
      // client 侧持 W 明文 = 调用方编排错误（server 持权重的 2PC 主轴，
      // §2.1；client 传 LocalPlain W 是明文泄露级编排错误——P2 显式拒绝）。
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInvalidArgument, "matmul-ot online: LocalPlain W on client"});
    }
    w_this = args[1].plain;
  } else {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "matmul-ot online: bad W input kind"});
  }

  // ---- 1) 物料：triple (A, B, C) 份额（acquire 统一收口）----
  auto material = ctx.pool().acquire(sharea::share::triple_material_type(),
                                     sharea::share::triple_matmul_shape(m_m, m_k, m_n));
  if (material.is_err()) {
    return Result<std::vector<Share>>::err(material.error());
  }
  const SecretVec& tri = material.value().data;
  const std::uint64_t* a_this = tri.data();            // [A] 本方（M*K）
  const std::uint64_t* b_this = tri.data() + mk;       // [B] 本方（K*N）
  const std::uint64_t* c_this = tri.data() + mk + kn;  // [C] 本方（M*N）

  // ---- 2) e_i = <x>_i − <A>_i；f_i = <W>_i − <B>_i（本地环运算）----
  std::vector<std::uint64_t> e(mk);
  std::vector<std::uint64_t> f(kn);
  for (std::size_t i = 0; i < mk; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕（development-plan §2.1）。
    e[i] = x_share[i] - a_this[i];
  }
  for (std::size_t i = 0; i < kn; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    f[i] = w_this[i] - b_this[i];
  }

  // ---- 3) 互发 (e_i, f_i)（一轮；通信序：双方对称先 send 后 recv）----
  IChannel& ch = ctx.channel();
  ch.send(to_bytes(e.data(), mk));
  ch.send(to_bytes(f.data(), kn));
  Result<Buffer> peer1 = ch.recv();
  if (peer1.is_err()) {
    return Result<std::vector<Share>>::err(peer1.error());
  }
  Result<Buffer> peer2 = ch.recv();
  if (peer2.is_err()) {
    return Result<std::vector<Share>>::err(peer2.error());
  }
  std::vector<std::uint64_t> e_peer(mk);
  std::vector<std::uint64_t> f_peer(kn);
  if (!from_bytes(peer1.value(), e_peer.data(), mk) ||
      !from_bytes(peer2.value(), f_peer.data(), kn)) {
    // 长度是公开元数据（§4.8）。
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kChannelClosed, "matmul-ot online: peer frame size mismatch"});
  }
  // 公开重构：e = x − A、f = W − B。
  for (std::size_t i = 0; i < mk; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    e[i] += e_peer[i];
  }
  for (std::size_t i = 0; i < kn; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    f[i] += f_peer[i];
  }

  // ---- 4) <y>_i = <C>_i + e·<W>_i + <x>_i·f − i·(e·f) ----
  // 展开为逐输出元素循环（行主序 y[i*n+j]）：
  //   acc = <C>_[i,j] + Σ_k e[i,k]·<W>_[k,j] + Σ_k <x>_[i,k]·f[k,j] − i·(Σ_k e[i,k]·f[k,j])
  const bool is_p0 = (ctx.party_id() == 0);
  SecretVec y(mn);
  for (std::size_t i = 0; i < m_m; ++i) {
    for (std::size_t j = 0; j < m_n; ++j) {
      std::uint64_t acc = c_this[i * m_n + j];
      std::uint64_t ef = 0;
      for (std::size_t k = 0; k < m_k; ++k) {
        // SCL_WRAPAROUND: 环乘加（公开×份额/公开×公开的本地积），有意环绕。
        acc += e[i * m_k + k] * w_this[k * m_n + j];
        acc += x_share[i * m_k + k] * f[k * m_n + j];
        ef += e[i * m_k + k] * f[k * m_n + j];
      }
      if (is_p0) {
        // SCL_WRAPAROUND: 环减法（公开积份额化归 P0），有意环绕。
        acc -= ef;
      }
      y[i * m_n + j] = acc;
    }
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(y))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

BackendMeta MatMulOtBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"matmul", "ot"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 基线本体（backend.h 注记语义）：comm ≡ 1.0；lat_online ≡ 1.0
  // （64³ 实测 online 345 µs）。数据源：benchmarks/results/matmul_ncs_aarch64.json
  // （matmul ot 64x64x64 online_bytes=131072, online_ns=345150；scl-bench/1.0，
  // NCS aarch64，SimChannel 双方合计口径，2026-11-30）。
  m.cost.comm_online = 1.0;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4；IKNP 真离线 M2+ 按实测再校准）
  m.cost.lat_online = 1.0;
  m.cost.lat_offline = 0.0;   // dealer 物料生成不计入离线时延（SCHEMA.md §4-4）
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7：SCL_REGISTER_BACKEND 只在 .cpp）----
SCL_REGISTER_BACKEND("matmul", "ot", ::sharea::ops::backends::MatMulOtBackend)
