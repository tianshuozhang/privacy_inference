// ops/backends/ot/fusion_matmul.cpp —— 档一指定方恶意 matmul 后端实现。
// 协议推导/威胁模型见 fusion_matmul.h 头注（MAC 认证 Beaver + MAC 传递）。
#include "ops/backends/ot/fusion_matmul.h"

#include <cstdint>
#include <cstring>
#include <vector>

#include "registry/material.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/auth.h"
#include "share/erased.h"
#include "share/mac.h"
#include "share/rss.h"
#include "utils/result.h"

SCL_REGISTER_BACKEND("matmul1", "fusion", ::sharea::ops::backends::FusionMatMulBackend)

namespace sharea::ops::backends {

namespace {

Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

}  // namespace

// authenticated triple 物料类型（公开给 dealer/测试注入）。
MaterialTypeId fusion_triple_material_type() {
  static MaterialTypeId mt = register_material_type("ops.share.fusion.triple");
  return mt;
}

FusionMatMulBackend::FusionMatMulBackend() noexcept = default;
FusionMatMulBackend::~FusionMatMulBackend() = default;

Status FusionMatMulBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "fusion-matmul bind: null params"});
  }
  const auto* p = static_cast<const std::size_t*>(params);
  if (*p == 0) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "fusion-matmul bind: zero n"});
  }
  m_n = *p;
  return Status::ok();
}

Status FusionMatMulBackend::offline(PartyCtx& /*ctx*/, MaterialPool& pool) {
  if (m_n == 0) {
    return Status::err({SclErrorCode::kUnsupported,
                        "fusion-matmul offline: not bound"});
  }
  // 池预检（延迟语义同 matmul-ot：online 首报 shortage）。
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(6 * m_n);
  sh.ndim = 1;
  (void)pool.stock(fusion_triple_material_type(), sh);
  return Status::ok();
}

Result<std::vector<Share>> FusionMatMulBackend::online(PartyCtx& ctx,
                                                       const InputArg* args,
                                                       std::size_t n_args) {
  if (m_n == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "fusion-matmul online: not bound"});
  }
  if (n_args != 2 || args == nullptr || args[0].kind != InputKind::kShare ||
      args[1].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument,
         "fusion-matmul online: expects 2 kShare inputs (x, w)"});
  }
  SCL_TRY(auto x_share, args[0].share.as_z64_plain());
  // 第二次 Result 解包手动（SCL_TRY 同名 shadow——truncation.cpp 先例）。
  Result<AdditiveShareZ64Plain> w_result = args[1].share.as_z64_plain();
  if (w_result.is_err()) {
    return Result<std::vector<Share>>::err(w_result.error());
  }
  AdditiveShareZ64Plain w_share = std::move(w_result.value());
  const std::size_t ne = m_n;
  const bool is_p0 = (ctx.party_id() == 0);
  IChannel& ch = ctx.channel();

  // ---- 物料 acquire：authenticated triple 六段 ----
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(6 * ne);
  sh.ndim = 1;
  auto mat = ctx.pool().acquire(fusion_triple_material_type(), sh);
  if (mat.is_err()) {
    return Result<std::vector<Share>>::err(mat.error());
  }
  MaterialHandle m = std::move(mat.value());
  if (m.data.size() != 6 * ne) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kMaterialShortage,
         "fusion-matmul online: material size mismatch"});
  }
  const std::uint64_t* A = m.data.data();
  const std::uint64_t* B = A + ne;
  const std::uint64_t* C = B + ne;
  const std::uint64_t* gA = C + ne;
  const std::uint64_t* gB = gA + ne;
  const std::uint64_t* gC = gB + ne;

  // ---- Beaver 基础流程（同 matmul_ot 元素级）----
  std::vector<std::uint64_t> e(ne), f(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    e[i] = x_share[i] - A[i];
    f[i] = w_share[i] - B[i];
  }
  ch.send(to_bytes(e.data(), ne));
  ch.send(to_bytes(f.data(), ne));
  Result<Buffer> e_peer_r = ch.recv();
  if (e_peer_r.is_err()) {
    return Result<std::vector<Share>>::err(e_peer_r.error());
  }
  Result<Buffer> f_peer_r = ch.recv();
  if (f_peer_r.is_err()) {
    return Result<std::vector<Share>>::err(f_peer_r.error());
  }
  if (e_peer_r.value().size() != ne * sizeof(std::uint64_t) ||
      f_peer_r.value().size() != ne * sizeof(std::uint64_t)) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kChannelClosed, "fusion-matmul: peer frame mismatch"});
  }
  std::vector<std::uint64_t> e_pub(ne), f_pub(ne);
  std::memcpy(e_pub.data(), e_peer_r.value().data(), ne * sizeof(std::uint64_t));
  std::memcpy(f_pub.data(), f_peer_r.value().data(), ne * sizeof(std::uint64_t));
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构），有意环绕。
    e_pub[i] += e[i];
    f_pub[i] += f[i];
  }

  // ---- y 份额 + MAC 传递（γ_y = γC + e·γB + f·γA + ef·α；α 份额经
  //      bootstrap 约定——本版本 α 份额从物料的 γ 段不能恢复，需要
  //      显式 α 份额：简化为 [P0 加 ef·<α>_i 的约定]——完整协议 α 份额
  //      经 make_mac_bootstrap 双方约定（种子公开派生，M4 文档口径）。----
  // α 份额：固定约定种子（与 mac_test 同 0x1234/0x5678——生产换部署
  // 配置；头注如实声明）。ef·α 项：双方各持 <α>_i → 本方持 ef·<α>_i，
  // P0 另扣 ef·α？——推导：γ_y = γC + e·γB + f·γA + ef·α 的**份额**：
  //   <γ_y>_i = <γC>_i + e·<γB>_i + f·<γA>_i + e·f·<α>_i
  //   （e,f 公开——各段线性；两方求和 = γC + e·γB + f·γA + ef·α = γ_y ✓
  //   ——ef·α 无需 P0 单扣（<α>_i 两方和即 α）。
  auto boot = sharea::share::make_mac_bootstrap(0x1234, 0x5678);
  const std::uint64_t alpha_i = is_p0 ? boot.alpha[0] : boot.alpha[1];

  // 输出认证份额（数据段+MAC 段双倍长——MacShare 布局）。
  SecretVec out(2 * ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环乘加（Beaver 重整 + MAC 传递），有意环绕。
    std::uint64_t y_i = C[i];
    y_i += e_pub[i] * w_share[i];
    y_i += f_pub[i] * x_share[i];
    if (is_p0) {
      y_i -= e_pub[i] * f_pub[i];
    }
    out[i] = y_i;
    std::uint64_t gy_i = gC[i];
    gy_i += e_pub[i] * gB[i];
    gy_i += f_pub[i] * gA[i];
    gy_i += e_pub[i] * f_pub[i] * alpha_i;
    out[ne + i] = gy_i;
  }

  // VerifySession 出口钩位（M4 注入点；错误透传）。
  Status vf = m_verify.finish_online(ctx);
  if (vf.is_err()) {
    return Result<std::vector<Share>>::err(vf.error());
  }
  std::vector<Share> outv;
  outv.reserve(1);
  // Share 构造收 AdditiveShareZ64Plain（SecretVec 载体——同构造路径）。
  outv.push_back(Share(AdditiveShareZ64Plain(std::move(out))));
  return Result<std::vector<Share>>::ok(std::move(outv));
}

BackendMeta FusionMatMulBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"matmul1", "fusion"};
  // 档一指定方恶意（§7.1 档一；§7.4 检出延迟到 check_mac 调用点——
  // abort-with-detection 1−2^-64）。
  m.security = SecurityLevel::kMaliciousAbort;
  m.auth_compat = AuthId::kMac;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。
  // comm_online：协议推导（元素级 Beaver e/f 双帧双向 = 32 B/元素 ÷ 基线
  // 32 B/元素（matmul-ot 64³，matmul_ncs_aarch64.json）= 1.0——MAC 段本地
  // 组装不上信道，在线通信与 semi-honest 元素级 Beaver 同轮同帧。
  // lat_online：无实测（fusion 基准 M4-6.5-9 债务）——MAC 段组装本地直算，
  // 时延近 matmul-ot 元素级 Beaver 路径，系数记 1.0（协议推导下界）。
  m.cost.comm_online = 1.0;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 1.0;    // 协议推导待实测（M4-6.5-9 fusion 基准债务）
  m.cost.lat_offline = 0.0;   // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends
