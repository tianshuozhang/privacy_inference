// ops/backends/ot/ln_fused_ot.cpp —— LayerNorm-Fused-OT 后端实现
// （M3-6.4-3 算子融合 BLB 路线；融合语义声明/协议/物料账单见 ln_fused_ot.h 头注）
#include "ops/backends/ot/ln_fused_ot.h"

#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "ops/transformer/ln_fused.h"  // LnFusedParams（bind 的 params 类型）
#include "registry/backend.h"           // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "runtime/channel.h"
#include "share/triple.h"
#include "share/truncation.h"
#define SCL_TRYN2(decl, expr) auto scl_try_result_2_ = (expr); if (scl_try_result_2_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_2_.error()); } decl = std::move(scl_try_result_2_).value()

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

// Goldschmidt 迭代数（同 layernorm_ot.cpp：k = 10 = 6 轮 σ 路径 + 4 轮精化）。
constexpr std::size_t kGoldIterations = 10;

// 阶段 D 物料槽位数（同 layernorm_ot.cpp：10 轮 × 3 + σ 终乘 1 = 31）。
constexpr std::size_t kGoldSlots = kGoldIterations * 3 + 1;

// 单元素 SecretVec 构造辅助。
SecretVec scalar_vec(std::uint64_t v) {
  SecretVec s(1);
  s[0] = v;
  return s;
}

// ---- Beaver 向量乘法子步（v̂²/p/q；同 layernorm_ot.cpp 的份额代数）----
Result<SecretVec> beaver_mul_vec(const std::uint64_t* a, const std::uint64_t* b,
                                 std::size_t an, PartyCtx& ctx, MaterialPool& pool) {
  auto material = pool.acquire(sharea::share::triple_material_type(),
                               sharea::share::triple_shape(an));
  if (material.is_err()) {
    return Result<SecretVec>::err(material.error());
  }
  const SecretVec& tri = material.value().data;

  std::vector<std::uint64_t> e(an);
  std::vector<std::uint64_t> f(an);
  for (std::size_t i = 0; i < an; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕（development-plan §2.1）。
    e[i] = a[i] - tri[i];
    f[i] = b[i] - tri[an + i];
  }

  IChannel& ch = ctx.channel();
  ch.send(to_bytes(e.data(), an));
  ch.send(to_bytes(f.data(), an));
  Result<Buffer> pe1 = ch.recv();
  if (pe1.is_err()) {
    return Result<SecretVec>::err(pe1.error());
  }
  Result<Buffer> pe2 = ch.recv();
  if (pe2.is_err()) {
    return Result<SecretVec>::err(pe2.error());
  }
  std::vector<std::uint64_t> e_peer(an);
  std::vector<std::uint64_t> f_peer(an);
  if (!from_bytes(pe1.value(), e_peer.data(), an) ||
      !from_bytes(pe2.value(), f_peer.data(), an)) {
    return Result<SecretVec>::err(
        {SclErrorCode::kChannelClosed, "lnfused-ot online: beaver frame size mismatch"});
  }
  for (std::size_t i = 0; i < an; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构），有意环绕。
    e[i] += e_peer[i];
    f[i] += f_peer[i];
  }

  // <a·b>_i = <C>_i + e·<b>_i + f·<a>_i − i·(e·f)（公开积份额化归 P0——
  // 公开常数单方承担规则：i·(e·f) 项仅 P0 承担，双方各承担会份额和翻倍）。
  const bool is_p0 = (ctx.party_id() == 0);
  SecretVec out(an);
  for (std::size_t i = 0; i < an; ++i) {
    // SCL_WRAPAROUND: 环乘加（Beaver 重整），有意环绕。
    std::uint64_t acc = tri[2 * an + i];
    acc += e[i] * b[i];
    acc += f[i] * a[i];
    if (is_p0) {
      // SCL_WRAPAROUND: 环减法（公开积份额化归 P0），有意环绕。
      acc -= e[i] * f[i];
    }
    out[i] = acc;
  }
  return Result<SecretVec>::ok(std::move(out));
}

// ---- Beaver 标量乘法子步（阶段 D gold 槽物料版；同 layernorm_ot.cpp）----
Result<std::uint64_t> beaver_mul_slot(const std::uint64_t* a, const std::uint64_t* b,
                                      const SecretVec& gold, std::size_t slot,
                                      PartyCtx& ctx) {
  std::uint64_t e = a[0] - gold[slot];                 // SCL_WRAPAROUND: 环减，有意环绕。
  std::uint64_t f = b[0] - gold[kGoldSlots + slot];     // SCL_WRAPAROUND: 环减，有意环绕。

  IChannel& ch = ctx.channel();
  ch.send(to_bytes(&e, 1));
  ch.send(to_bytes(&f, 1));
  Result<Buffer> pe1 = ch.recv();
  if (pe1.is_err()) {
    return Result<std::uint64_t>::err(pe1.error());
  }
  Result<Buffer> pe2 = ch.recv();
  if (pe2.is_err()) {
    return Result<std::uint64_t>::err(pe2.error());
  }
  std::uint64_t e_peer = 0;
  std::uint64_t f_peer = 0;
  if (!from_bytes(pe1.value(), &e_peer, 1) || !from_bytes(pe2.value(), &f_peer, 1)) {
    return Result<std::uint64_t>::err(
        {SclErrorCode::kChannelClosed, "lnfused-ot online: goldschmidt frame size mismatch"});
  }
  // SCL_WRAPAROUND: 环加法（公开重构），有意环绕。
  e += e_peer;
  f += f_peer;

  // <a·b>_i = <C>_i + e·<b>_i + f·<a>_i − i·(e·f)（i·(e·f) 仅 P0——单方承担规则）。
  const bool is_p0 = (ctx.party_id() == 0);
  std::uint64_t acc = gold[2 * kGoldSlots + slot];
  acc += e * b[0];  // SCL_WRAPAROUND: 环乘加，有意环绕。
  acc += f * a[0];  // SCL_WRAPAROUND: 环乘加，有意环绕。
  if (is_p0) {
    acc -= e * f;  // SCL_WRAPAROUND: 环减法，有意环绕。
  }
  return Result<std::uint64_t>::ok(acc);
}

// trunc_share 的单标量便捷封装（份额化 + 截断 + 取首元素）。
Result<std::uint64_t> trunc_scalar(std::uint64_t raw, unsigned s, PartyCtx& ctx) {
  AdditiveShareZ64Plain in(scalar_vec(raw));
  SCL_TRYN2(auto out, sharea::share::trunc_share(in, s, ctx.party(), ctx.pool()));
  return Result<std::uint64_t>::ok(out[0]);
}

// ---- LayerNorm 行协议（阶段 A-E；份额代数逐字沿用 layernorm_ot.cpp online，
//      抽出行级函数供融合后端逐行调用）----
// 输入：x_share（ne 元素 scale s 的本方份额——融合点：直接来自阶段 2 的
// trunc_share 产物 SecretVec 域，不经 Share 边界）；γ/β 本方消费指针
// （份额或 server 明文）；输出：y 行份额（ne 元素，scale s）。
// 物料：头注账单的"逐行 LN 段"部分（triple(N)×3 / triple(31)×1 /
// trunc(s,1)×11 / trunc(s,N)×2 / trunc(2s,1)×11 / trunc(1,1)×10 份）。
Result<SecretVec> layernorm_row(const std::uint64_t* x_share, const std::uint64_t* gamma_this,
                               const std::uint64_t* beta_this, std::size_t ne, unsigned s,
                               PartyCtx& ctx) {
  const std::uint64_t two_pow_s = std::uint64_t(1) << s;
  const std::uint64_t q1 = two_pow_s / ne;
  const bool is_p0 = (ctx.party_id() == 0);

  // ---- 阶段 A：μ = Σx/n ----
  std::uint64_t sum_x = 0;
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（本地份额求和），有意环绕。
    sum_x += x_share[i];
  }
  // SCL_WRAPAROUND: 环数乘（公开常数 q₁），有意环绕。
  auto mu_tr = trunc_scalar(sum_x * q1, s, ctx);
  if (mu_tr.is_err()) {
    return Result<SecretVec>::err(mu_tr.error());
  }
  const std::uint64_t mu_i = mu_tr.value();

  // ---- 阶段 B：v̂ = x − μ（本地环减）----
  SecretVec vhat(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    vhat[i] = x_share[i] - mu_i;
  }

  // ---- 阶段 C：var = Σv̂²/n ----
  auto v2_result = beaver_mul_vec(vhat.data(), vhat.data(), ne, ctx, ctx.pool());
  if (v2_result.is_err()) {
    return Result<SecretVec>::err(v2_result.error());
  }
  SecretVec v2_raw = std::move(v2_result.value());
  std::uint64_t sum_v2 = 0;
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    sum_v2 += v2_raw[i];
  }
  // SCL_WRAPAROUND: 环数乘（公开常数 q₁），有意环绕。
  auto var_result = trunc_scalar(sum_v2 * q1, 2 * s, ctx);
  if (var_result.is_err()) {
    return Result<SecretVec>::err(var_result.error());
  }
  AdditiveShareZ64Plain var_share(scalar_vec(var_result.value()));

  // ---- 阶段 D：Goldschmidt z → 1/σ（k = 10 轮）----
  auto gold_acquire = ctx.pool().acquire(sharea::share::triple_material_type(),
                                         sharea::share::triple_shape(kGoldSlots));
  if (gold_acquire.is_err()) {
    return Result<SecretVec>::err(gold_acquire.error());
  }
  const SecretVec& gold = gold_acquire.value().data;
  std::size_t gold_slot = 0;

  // z₀ = 1.0（公开常数份额化：**仅 P0 持 2^s、P1 持 0**——单方承担规则自查点：
  // 双方各加一次 2^s 会使份额和 = 2·2^s，经典双倍错误）。
  std::uint64_t z = is_p0 ? two_pow_s : 0;  // scale s

  for (std::size_t it = 0; it < kGoldIterations; ++it) {
    (void)it;  // 轮计数仅作文档锚（无轮相关分支）
    SecretVec z_vec = scalar_vec(z);

    // 1) z² = Beaver_slot(z, z)（raw scale 2s）。
    auto zsq_raw_r = beaver_mul_slot(z_vec.data(), z_vec.data(), gold, gold_slot, ctx);
    if (zsq_raw_r.is_err()) {
      return Result<SecretVec>::err(zsq_raw_r.error());
    }
    ++gold_slot;
    SecretVec zsq_vec = scalar_vec(zsq_raw_r.value());

    // 2) u = trunc(var·z², 2s)。
    auto u_mul = beaver_mul_slot(var_share.data(), zsq_vec.data(), gold, gold_slot, ctx);
    if (u_mul.is_err()) {
      return Result<SecretVec>::err(u_mul.error());
    }
    ++gold_slot;
    auto u_tr = trunc_scalar(u_mul.value(), 2 * s, ctx);
    if (u_tr.is_err()) {
      return Result<SecretVec>::err(u_tr.error());
    }
    const std::uint64_t u_i = u_tr.value();

    // 3) g = (3−u)·2^s 份额（scale s）：份额和 = 3·2^s − u_int——
    //    **公开常数 3·2^s 仅 P0 吸收**（单方承担规则自查点）、双方侧各持 −<u>_i。
    //    trunc 1 位后 Σh = floor((3·2^s − u_int)/2) = (3−u)/2·2^s（1-ulp 内）。
    //    （同 layernorm_ot.cpp 的修正：先前 −2·<u>_i + 6·2^s 双倍代数使
    //    h = 3−u，产生 √2 增益 + u>3 时 h 负值翻号。）
    SecretVec g_vec = scalar_vec(0);
    {
      // SCL_WRAPAROUND: 环数乘（公开常数 −1），有意环绕。
      std::uint64_t base = 0 - u_i;
      if (is_p0) {
        // SCL_WRAPAROUND: 环加法（公开常数吸收），有意环绕。
        base += 3 * two_pow_s;
      }
      g_vec[0] = base;
    }
    AdditiveShareZ64Plain g_share(std::move(g_vec));
    auto h_tr = sharea::share::trunc_share(g_share, 1, ctx.party(), ctx.pool());
    if (h_tr.is_err()) {
      return Result<SecretVec>::err(h_tr.error());
    }
    AdditiveShareZ64Plain h_share(std::move(h_tr.value()));

    // 4) z_new = trunc(Beaver_slot(z, h), s)。
    auto zh_mul = beaver_mul_slot(z_vec.data(), h_share.data(), gold, gold_slot, ctx);
    if (zh_mul.is_err()) {
      return Result<SecretVec>::err(zh_mul.error());
    }
    ++gold_slot;
    auto z_tr = trunc_scalar(zh_mul.value(), s, ctx);
    if (z_tr.is_err()) {
      return Result<SecretVec>::err(z_tr.error());
    }
    z = z_tr.value();
  }

  // σ = var·z 终乘（gold 最后一槽；σ 值不进入 y 路径——对账确定性消费）。
  {
    SecretVec z_vec = scalar_vec(z);
    auto sigma_mul = beaver_mul_slot(var_share.data(), z_vec.data(), gold, gold_slot, ctx);
    if (sigma_mul.is_err()) {
      return Result<SecretVec>::err(sigma_mul.error());
    }
    ++gold_slot;
    (void)sigma_mul;
  }

  // ---- 阶段 E：y = v̂/σ·γ + β ----
  SecretVec z_broadcast(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    z_broadcast[i] = z;
  }
  auto p_mul = beaver_mul_vec(vhat.data(), z_broadcast.data(), ne, ctx, ctx.pool());
  if (p_mul.is_err()) {
    return Result<SecretVec>::err(p_mul.error());
  }
  AdditiveShareZ64Plain p_q(std::move(p_mul.value()));
  auto p_tr = sharea::share::trunc_share(p_q, s, ctx.party(), ctx.pool());
  if (p_tr.is_err()) {
    return Result<SecretVec>::err(p_tr.error());
  }
  AdditiveShareZ64Plain p_share(std::move(p_tr.value()));

  auto q_mul = beaver_mul_vec(p_share.data(), gamma_this, ne, ctx, ctx.pool());
  if (q_mul.is_err()) {
    return Result<SecretVec>::err(q_mul.error());
  }
  AdditiveShareZ64Plain q_q(std::move(q_mul.value()));
  auto q_tr = sharea::share::trunc_share(q_q, s, ctx.party(), ctx.pool());
  if (q_tr.is_err()) {
    return Result<SecretVec>::err(q_tr.error());
  }
  AdditiveShareZ64Plain q_share(std::move(q_tr.value()));

  SecretVec y(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（β 份额消费），有意环绕。
    y[i] = q_share[i] + beta_this[i];
  }
  return Result<SecretVec>::ok(std::move(y));
}

}  // namespace

Status LayerNormFusedOtBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "lnfused-ot bind: null params"});
  }
  const auto* p = static_cast<const LnFusedParams*>(params);
  if (p->M == 0 || p->K == 0 || p->N == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "lnfused-ot bind: zero dimension"});
  }
  if (p->N < 2) {
    // N < 2：每行 v̂ ≡ 0、var ≡ 0（除零域）——同 layernorm-ot 的构造期拒绝。
    return Status::err(
        {SclErrorCode::kInvalidArgument, "lnfused-ot bind: N must be >= 2"});
  }
  if (p->prescale_bits > 12) {
    // k > 12：var 下限低于定点可表示域——同 layernorm-ot 拒绝口径。
    return Status::err({SclErrorCode::kInvalidArgument,
                        "lnfused-ot bind: prescale_bits out of range"});
  }
  m_m = p->M;
  m_k = p->K;
  m_n = p->N;
  m_prescale = p->prescale_bits;
  return Status::ok();
}

Status LayerNormFusedOtBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_m == 0) {
    return Status::err({SclErrorCode::kUnsupported, "lnfused-ot offline: not bound"});
  }
  m_scale = ctx.scale();
  if (m_scale < 1 || m_scale > 30) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "lnfused-ot offline: scale out of range"});
  }
  const std::size_t n = m_n;
  // 池预检（延迟语义同 matmul-ot：物料账单见头注；不足由 online 首报）。
  Shape tsc1, tscn, ts2s1, ts1;
  tsc1.dims[0] = 1;   tsc1.ndim = 1;   // trunc(s) 的 11M 份 shape(1)（μ/每轮 z_new）
  tscn.dims[0] = static_cast<std::uint32_t>(n);  tscn.ndim = 1;  // trunc(s) 的 (M+2M) 份 shape(n)
  ts2s1.dims[0] = 1;  ts2s1.ndim = 1;   // trunc(2s) 的 11M 份 shape(1)（var + 每轮 u）
  ts1.dims[0] = 1;    ts1.ndim = 1;     // trunc(1) 的 10M 份 shape(1)（每轮 h）
  (void)pool.stock(sharea::share::triple_material_type(),
                   sharea::share::triple_matmul_shape(m_m, m_k, m_n));
  (void)pool.stock(sharea::share::triple_material_type(), sharea::share::triple_shape(n));
  (void)pool.stock(sharea::share::triple_material_type(), sharea::share::triple_shape(kGoldSlots));
  (void)pool.stock(sharea::share::trunc_material_type(m_scale), tsc1);
  (void)pool.stock(sharea::share::trunc_material_type(m_scale), tscn);
  (void)pool.stock(sharea::share::trunc_material_type(2 * m_scale), ts2s1);
  (void)pool.stock(sharea::share::trunc_material_type(1), ts1);
  // 预缩放物料键（k > 0 时新增 trunc(k, shape(n)) ×M 消费——头注账单 prescale 行）。
  if (m_prescale > 0) {
    Shape tsp;
    tsp.dims[0] = static_cast<std::uint32_t>(n);
    tsp.ndim = 1;
    (void)pool.stock(sharea::share::trunc_material_type(m_prescale), tsp);
  }
  return Status::ok();
}

Result<std::vector<Share>> LayerNormFusedOtBackend::online(PartyCtx& ctx, const InputArg* args,
                                                           std::size_t n) {
  if (m_m == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "lnfused-ot online: not bound"});
  }
  if (n != 4 || args == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "lnfused-ot online: expects 4 inputs"});
  }
  const unsigned s = (m_scale != 0) ? m_scale : ctx.scale();
  if (s < 1 || s > 30) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "lnfused-ot online: scale out of range"});
  }
  const std::size_t mm = m_m;
  const std::size_t kk = m_k;
  const std::size_t nn = m_n;
  const std::size_t mk = mm * kk;
  const std::size_t kn = kk * nn;
  const std::size_t mn = mm * nn;

  // VerifySession online 入口钩位（M3 直通；M4 校验注入点）。
  Status vb = m_verify.begin_online(ctx);
  if (vb.is_err()) {
    return Result<std::vector<Share>>::err(vb.error());
  }

  // ---- 输入形态展开（分支于公开元数据 kind/角色，SCL_CT_PUB）----
  // x：必须 kShare（壳已校验长度 M*K）。
  if (args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "lnfused-ot online: x must be kShare"});
  }
  SCL_TRYN2(auto x_share, args[0].share.as_z64_plain());

  // W：kShare（双方份额）或 kLocalPlain（server 明文——client 侧显式拒绝，
  // 对齐 matmul_ot 的 W 形态处理）。
  std::unique_ptr<AdditiveShareZ64Plain> w_share;
  const std::uint64_t* w_this = nullptr;
  if (args[1].kind == InputKind::kShare) {
    auto ws = args[1].share.as_z64_plain();
    if (ws.is_err()) {
      return Result<std::vector<Share>>::err(ws.error());
    }
    w_share = std::make_unique<AdditiveShareZ64Plain>(std::move(ws.value()));
    w_this = w_share->data();
  } else if (args[1].kind == InputKind::kLocalPlain) {
    if (!ctx.is_server()) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInvalidArgument, "lnfused-ot online: LocalPlain W on client"});
    }
    w_this = args[1].plain;
  } else {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "lnfused-ot online: bad W input kind"});
  }

  // γ/β：kShare 或 server kLocalPlain（client 侧 LocalPlain 显式拒绝——对齐
  // layernorm_ot 的 γ/β 形态处理）。
  std::unique_ptr<AdditiveShareZ64Plain> gamma_hold;
  std::unique_ptr<AdditiveShareZ64Plain> beta_hold;
  for (std::size_t k = 2; k < 4; ++k) {
    if (args[k].kind == InputKind::kShare) {
      auto sv = args[k].share.as_z64_plain();
      if (sv.is_err()) {
        return Result<std::vector<Share>>::err(sv.error());
      }
      (k == 2 ? gamma_hold : beta_hold) =
          std::make_unique<AdditiveShareZ64Plain>(std::move(sv.value()));
    } else if (args[k].kind == InputKind::kLocalPlain) {
      if (!ctx.is_server()) {
        return Result<std::vector<Share>>::err(
            {SclErrorCode::kInvalidArgument, "lnfused-ot online: LocalPlain gamma/beta on client"});
      }
    } else {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kUnsupported, "lnfused-ot online: bad gamma/beta input kind"});
    }
  }
  const std::uint64_t* gamma_this =
      (gamma_hold != nullptr) ? gamma_hold->data() : args[2].plain;
  const std::uint64_t* beta_this =
      (beta_hold != nullptr) ? beta_hold->data() : args[3].plain;

  // ============ 阶段 1：matmul 段（Beaver 矩阵版 1 轮——matmul_ot 步骤 1-4
  // 的份额代数原样；u = x·W raw scale 2s 的本方份额） ============
  auto material = ctx.pool().acquire(sharea::share::triple_material_type(),
                                     sharea::share::triple_matmul_shape(m_m, m_k, m_n));
  if (material.is_err()) {
    return Result<std::vector<Share>>::err(material.error());
  }
  const SecretVec& tri = material.value().data;
  const std::uint64_t* a_this = tri.data();             // [A] 本方（M*K）
  const std::uint64_t* b_this = tri.data() + mk;         // [B] 本方（K*N）
  const std::uint64_t* c_this = tri.data() + mk + kn;   // [C] 本方（M*N）

  // e = <x>_i − <A>_i（M*K）；f = <W>_i − <B>_i（K*N）（本地环减）。
  std::vector<std::uint64_t> e(mk);
  std::vector<std::uint64_t> f(kn);
  for (std::size_t i = 0; i < mk; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    e[i] = x_share[i] - a_this[i];
  }
  for (std::size_t i = 0; i < kn; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    f[i] = w_this[i] - b_this[i];
  }

  // 互发 (e, f)（1 轮；双方对称先 send 后 recv——同 matmul_ot 通信序）。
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
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kChannelClosed, "lnfused-ot online: peer frame size mismatch"});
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

  // <u>_i = <C>_i + e·<W>_i + <x>_i·f − i·(e·f)（i·(e·f) 仅 P0——
  // 公开常数单方承担规则自查点；raw scale 2s 不截断到中间份额对象）。
  const bool is_p0 = (ctx.party_id() == 0);
  SecretVec u_raw(mn);
  for (std::size_t i = 0; i < mm; ++i) {
    for (std::size_t j = 0; j < nn; ++j) {
      std::uint64_t acc = c_this[i * nn + j];
      std::uint64_t ef = 0;
      for (std::size_t t = 0; t < kk; ++t) {
        // SCL_WRAPAROUND: 环乘加（公开×份额/公开×公开的本地积），有意环绕。
        acc += e[i * kk + t] * w_this[t * nn + j];
        acc += x_share[i * kk + t] * f[t * nn + j];
        ef += e[i * kk + t] * f[t * nn + j];
      }
      if (is_p0) {
        // SCL_WRAPAROUND: 环减法（公开积份额化归 P0），有意环绕。
        acc -= ef;
      }
      u_raw[i * nn + j] = acc;
    }
  }

  // ============ 阶段 2+3：逐行重缩放 + LayerNorm（融合点本体：u_raw 行份额
  // trunc 后**SecretVec 域直传**给 LN 行协议——不经 Share 打包/解包边界，
  // 不产生中间 kernel 输出对象） ============
  SecretVec y_out(mn);
  for (std::size_t row = 0; row < mm; ++row) {
    // 行份额构造（SecretVec 拷贝——环元素级，非类型擦除边界）。
    SecretVec u_row(nn);
    for (std::size_t j = 0; j < nn; ++j) {
      u_row[j] = u_raw[row * nn + j];
    }
    AdditiveShareZ64Plain u_row_share(std::move(u_row));
    // U_row = trunc(u_row, s)（scale 2s → s；trunc_share 1 轮/行）。
    auto u_tr = sharea::share::trunc_share(u_row_share, s, ctx.party(), ctx.pool());
    if (u_tr.is_err()) {
      return Result<std::vector<Share>>::err(u_tr.error());
    }
    AdditiveShareZ64Plain u_row_scaled(std::move(u_tr.value()));

    // 阶段 2b（可选，Goldschmidt 精度带预缩放——bind 参数 prescale_bits = k > 0
    // 时激活）：U 行份额再截 k 位（等价预缩放 α = 2^-k），行 var 按 4^-k 落回
    // 精度带 [0.02, 2.9]；LN 缩放不变性 ⇒ 输出实数值不变（头注精度域声明的
    // 预缩放规则内建化——替换 bert_base 等调用方的链级手动 trunc 配平）。
    // k = 0 时零开销直通。分支于公开参数 m_prescale，SCL_CT_PUB。
    if (m_prescale > 0) {
      auto ps = sharea::share::trunc_share(u_row_scaled, m_prescale, ctx.party(),
                                           ctx.pool());
      if (ps.is_err()) {
        return Result<std::vector<Share>>::err(ps.error());
      }
      u_row_scaled = std::move(ps.value());
    }

    // LN 行协议（阶段 A-E；物料账单的"逐行 LN 段"部分）。
    auto y_row = layernorm_row(u_row_scaled.data(), gamma_this, beta_this, nn, s, ctx);
    if (y_row.is_err()) {
      return Result<std::vector<Share>>::err(y_row.error());
    }
    const SecretVec& row_out = y_row.value();
    for (std::size_t j = 0; j < nn; ++j) {
      y_out[row * nn + j] = row_out[j];
    }
  }

  // VerifySession online 出口钩位（M3 直通）。
  Status vf = m_verify.finish_online(ctx);
  if (vf.is_err()) {
    return Result<std::vector<Share>>::err(vf.error());
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(y_out))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

BackendMeta LayerNormFusedOtBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"lnfused", "ot"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。数据源：
  // benchmarks/results/bench_transformer.json（ln_fused ot 8x768x768：
  // online_bytes=10432256, online_ns=29880204；scl-bench/1.0，NCS aarch64）。
  // comm_online：每元素 10432256/(8·768·768) = 2.21 B ÷ 基线 32 B/元素
  // （matmul-ot 64³）≈ 0.069——融合摊薄（分步 layernorm+matmul 的通信
  // 经融合省去中间份额交换，M3-6.4-3）。
  // lat_online：29880204 ns ÷ 基准 345150 ns（matmul-ot 64³ online）≈ 86.6
  // （绝对时延高是形状 8·768·768 >> 64³ 所致；逐元素时延低于分步链）。
  m.cost.comm_online = 0.069;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 86.6;
  m.cost.lat_offline = 0.0;  // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7：SCL_REGISTER_BACKEND 只在 .cpp）----
SCL_REGISTER_BACKEND("lnfused", "ot", ::sharea::ops::backends::LayerNormFusedOtBackend)
