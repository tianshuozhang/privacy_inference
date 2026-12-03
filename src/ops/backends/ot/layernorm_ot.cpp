// ops/backends/ot/layernorm_ot.cpp —— LayerNorm-OT 后端实现
// （development-plan.md §6.4-1；协议/精度域声明/物料账单见 layernorm_ot.h 头注）
#include "ops/backends/ot/layernorm_ot.h"

#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "ops/transformer/layernorm.h"  // LayerNormParams（bind 的 params 类型）
#include "registry/backend.h"            // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "runtime/channel.h"
#include "share/triple.h"
#include "share/truncation.h"
#define SCL_TRYN2(decl, expr) auto scl_try_result_2_ = (expr); if (scl_try_result_2_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_2_.error()); } decl = std::move(scl_try_result_2_).value()
#define SCL_TRYN3(decl, expr) auto scl_try_result_3_ = (expr); if (scl_try_result_3_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_3_.error()); } decl = std::move(scl_try_result_3_).value()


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

// Goldschmidt 迭代数（头注精度域声明的 k = 10 = 6 轮 σ 路径 + 4 轮 1/σ 精化）。
constexpr std::size_t kGoldIterations = 10;

// 阶段 D 物料槽位数（头注账单：10 轮 × 3 Beaver + σ 终乘 1 槽 = 31）。
constexpr std::size_t kGoldSlots = kGoldIterations * 3 + 1;

// 单元素 SecretVec 构造辅助。
SecretVec scalar_vec(std::uint64_t v) {
  SecretVec s(1);
  s[0] = v;
  return s;
}

// ---- Beaver 向量乘法子步（v̂²/p/q 三处；协议见头注正确性节）----
//
// 输入：a/b 的本方份额（an 元素，scale s）；物料：pool 一份 triple_shape(an)
// （布局 [A(an); B(an); C(an)]）；输出：<a·b>_i（raw scale 2s——截断归调用方，
// 对齐 matmul_ot 的定点语义）。
Result<SecretVec> beaver_mul_vec(const std::uint64_t* a, const std::uint64_t* b,
                                 std::size_t an, PartyCtx& ctx, MaterialPool& pool) {
  auto material = pool.acquire(sharea::share::triple_material_type(),
                               sharea::share::triple_shape(an));
  if (material.is_err()) {
    return Result<SecretVec>::err(material.error());
  }
  const SecretVec& tri = material.value().data;

  // e_i = <a>_i − <A>_i；f_i = <b>_i − <B>_i（本地环减）。
  std::vector<std::uint64_t> e(an);
  std::vector<std::uint64_t> f(an);
  for (std::size_t i = 0; i < an; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕（development-plan §2.1）。
    e[i] = a[i] - tri[i];
    f[i] = b[i] - tri[an + i];
  }

  // 互发 (e_i, f_i)（1 轮；双方对称先 send 后 recv——同 matmul_ot 通信序）。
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
    // 长度是公开元数据（§4.8）。
    return Result<SecretVec>::err(
        {SclErrorCode::kChannelClosed, "layernorm-ot online: peer frame size mismatch"});
  }
  // 公开重构：e = a − A、f = b − B。
  for (std::size_t i = 0; i < an; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    e[i] += e_peer[i];
    f[i] += f_peer[i];
  }

  // <a·b>_i = <C>_i + e·<b>_i + f·<a>_i − i·(e·f)（头注正确性公式）。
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

// ---- Beaver 标量乘法子步（阶段 D 专用：gold 槽物料版）----
//
// 输入：a/b 的本方单元素份额；物料：gold（triple_shape(kGoldSlots) 单份的
// [A(kGoldSlots); B(kGoldSlots); C(kGoldSlots)]），slot 为本乘法消费的槽位
// （调用方推进游标——头注账单）；输出：<a·b>_i（raw scale 2s）。
// 通信与 beaver_mul_vec 同构（每乘法 2 帧双向，e/f 公开交换）。
Result<std::uint64_t> beaver_mul_slot(const std::uint64_t* a, const std::uint64_t* b,
                                      const SecretVec& gold, std::size_t slot,
                                      PartyCtx& ctx) {
  // e_i = <a>_i − <A>_i；f_i = <b>_i − <B>_i。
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
        {SclErrorCode::kChannelClosed, "layernorm-ot online: goldschmidt frame size mismatch"});
  }
  // SCL_WRAPAROUND: 环加法（公开重构），有意环绕。
  e += e_peer;
  f += f_peer;

  // <a·b>_i = <C>_i + e·<b>_i + f·<a>_i − i·(e·f)。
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
  SCL_TRY(auto out, sharea::share::trunc_share(in, s, ctx.party(), ctx.pool()));
  return Result<std::uint64_t>::ok(out[0]);
}

}  // namespace

Status LayerNormOtBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "layernorm-ot bind: null params"});
  }
  const auto* p = static_cast<const LayerNormParams*>(params);
  if (p->n < 2) {
    // n < 2：v̂ ≡ 0、var ≡ 0（除零域）；n=0 无意义。
    return Status::err(
        {SclErrorCode::kInvalidArgument, "layernorm-ot bind: n must be >= 2"});
  }
  if (p->prescale_bits > 12) {
    // k > 12：var 下限 0.02·4^-12 < 2.4e-8 低于定点可表示域——拒绝。
    return Status::err({SclErrorCode::kInvalidArgument,
                        "layernorm-ot bind: prescale_bits out of range"});
  }
  m_n = p->n;
  m_prescale = p->prescale_bits;
  return Status::ok();
}

Status LayerNormOtBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_n == 0) {
    return Status::err({SclErrorCode::kUnsupported, "layernorm-ot offline: not bound"});
  }
  m_scale = ctx.scale();
  if (m_scale < 1 || m_scale > 30) {
    // s ∈ [1, 30]（2s ≤ 60：截断链 2s 位 headroom 边界——头注数值域声明）。
    return Status::err(
        {SclErrorCode::kInvalidArgument, "layernorm-ot offline: scale out of range"});
  }
  const std::size_t n = m_n;
  // 池预检（延迟语义同 matmul-ot：物料账单见头注；不足由 online 首报）。
  // （trunc 物料按 (type, shape) 键预检——数量消费（11×shape(1) 等）由
  // online 逐次 acquire 保证；stock 只确认键存在性。）
  Shape tsc1, tscn, ts2s1, ts1;
  tsc1.dims[0] = 1;   tsc1.ndim = 1;   // trunc(s) 的 11 份 shape(1)（μ/每轮 z_new）
  tscn.dims[0] = static_cast<std::uint32_t>(n);  tscn.ndim = 1;  // trunc(s) 的 2 份 shape(n)（p/q）
  ts2s1.dims[0] = 1;  ts2s1.ndim = 1;  // trunc(2s) 的 11 份 shape(1)（var + 每轮 u）
  ts1.dims[0] = 1;     ts1.ndim = 1;    // trunc(1) 的 10 份 shape(1)（每轮 h）
  (void)pool.stock(sharea::share::triple_material_type(), sharea::share::triple_shape(n));
  (void)pool.stock(sharea::share::triple_material_type(), sharea::share::triple_shape(kGoldSlots));
  (void)pool.stock(sharea::share::trunc_material_type(m_scale), tsc1);
  (void)pool.stock(sharea::share::trunc_material_type(m_scale), tscn);
  (void)pool.stock(sharea::share::trunc_material_type(2 * m_scale), ts2s1);
  (void)pool.stock(sharea::share::trunc_material_type(1), ts1);
  // 预缩放物料键（k > 0 时新增 trunc(k, shape(n)) 消费——头注账单 prescale 行）。
  if (m_prescale > 0) {
    Shape tsp;
    tsp.dims[0] = static_cast<std::uint32_t>(n);
    tsp.ndim = 1;
    (void)pool.stock(sharea::share::trunc_material_type(m_prescale), tsp);
  }
  return Status::ok();
}

Result<std::vector<Share>> LayerNormOtBackend::online(PartyCtx& ctx, const InputArg* args,
                                                     std::size_t n) {
  if (m_n == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "layernorm-ot online: not bound"});
  }
  if (n != 3 || args == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "layernorm-ot online: expects 3 inputs"});
  }
  const unsigned s = (m_scale != 0) ? m_scale : ctx.scale();
  if (s < 1 || s > 30) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "layernorm-ot online: scale out of range"});
  }
  const std::size_t ne = m_n;

  // VerifySession online 入口钩位（M3 直通；M4 校验注入点——接入契约见
  // ops/verify_session.h 头注）。
  Status vb = m_verify.begin_online(ctx);
  if (vb.is_err()) {
    return Result<std::vector<Share>>::err(vb.error());
  }

  // ---- 输入形态展开（分支于公开元数据 kind/角色，SCL_CT_PUB）----
  // x：必须 kShare（壳已校验长度）。
  if (args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "layernorm-ot online: x must be kShare"});
  }
  SCL_TRYN2(auto x_share, args[0].share.as_z64_plain());

  // ---- 阶段 P（Goldschmidt 精度带预缩放，公开参数 k = m_prescale）----
  // x 份额先截 k 位（trunc_share 概率截断——headroom 域内精确的 floor 语义）：
  // 截后环值读作 scale s = 原值·2^-k（等价预缩放 α = 2^-k），行 var 按 4^-k
  // 落回精度带 [0.02, 2.9]；LN 对输入缩放不变 ⇒ 输出 y 实数值不变（头注
  // "Goldschmidt 精度域声明"的组合规则内建化）。k = 0 时零开销直通。
  if (m_prescale > 0) {
    AdditiveShareZ64Plain x_in(std::move(x_share));
    auto ps = sharea::share::trunc_share(x_in, m_prescale, ctx.party(), ctx.pool());
    if (ps.is_err()) {
      return Result<std::vector<Share>>::err(ps.error());
    }
    x_share = std::move(ps.value());
  }

  // γ/β：kShare（双方份额）或 kLocalPlain（server 明文——份额化视角
  // <γ>_server = γ、<γ>_client = 0；client 侧 kLocalPlain 显式拒绝）。
  // heap 持有（unique_ptr）统一两形态消费指针（同 matmul_ot 的 W 处理）。
  std::unique_ptr<AdditiveShareZ64Plain> gamma_hold;
  std::unique_ptr<AdditiveShareZ64Plain> beta_hold;
  for (std::size_t k = 1; k < 3; ++k) {
    if (args[k].kind == InputKind::kShare) {
      auto sv = args[k].share.as_z64_plain();
      if (sv.is_err()) {
        return Result<std::vector<Share>>::err(sv.error());
      }
      (k == 1 ? gamma_hold : beta_hold) =
          std::make_unique<AdditiveShareZ64Plain>(std::move(sv.value()));
    } else if (args[k].kind == InputKind::kLocalPlain) {
      if (!ctx.is_server()) {
        // client 持 γ/β 明文 = 编排错误（server 持权重的 2PC 主轴——P2 显式拒绝）。
        return Result<std::vector<Share>>::err(
            {SclErrorCode::kInvalidArgument,
             "layernorm-ot online: LocalPlain gamma/beta on client"});
      }
      // client 侧调用的正确形态：kShare 零份额（对齐 matmul_ot W 形态——
      // 壳契约注释；client 侧走 kShare 分支，此处不达）。
    } else {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kUnsupported, "layernorm-ot online: bad gamma/beta input kind"});
    }
  }
  const std::uint64_t* gamma_this =
      (gamma_hold != nullptr) ? gamma_hold->data() : args[1].plain;
  const std::uint64_t* beta_this =
      (beta_hold != nullptr) ? beta_hold->data() : args[2].plain;

  // ---- 公开量化常数（1/n = q₁/2^s，1-ulp 量化）----
  const std::uint64_t two_pow_s = std::uint64_t(1) << s;
  const std::uint64_t q1 = two_pow_s / ne;

  // ============ 阶段 A：μ = Σx/n（本地求和 + 量化 + 截断） ============
  // <Σx>_i（本地环加）→ ×q₁（raw scale 2s）→ trunc s 位 → <μ>_i（scale s）。
  std::uint64_t sum_x = 0;
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（本地份额求和），有意环绕。
    sum_x += x_share[i];
  }
  // SCL_WRAPAROUND: 环数乘（公开常数 q₁），有意环绕。
  // 本函数共 2 处 SCL_TRY（函数作用域 1 处：x_share；for 块作用域 1 处：
  // zsq_raw——其余手动解包：宏展开的 scl_try_result_ 同名重定义，
  // truncation.cpp 同先例（is_err -> return err 透传，§5.1）。
  auto mu_tr = trunc_scalar(sum_x * q1, s, ctx);
  if (mu_tr.is_err()) {
    return Result<std::vector<Share>>::err(mu_tr.error());
  }
  const std::uint64_t mu_i = mu_tr.value();

  // ============ 阶段 B：v̂ = x − μ（本地） ============
  SecretVec vhat(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    vhat[i] = x_share[i] - mu_i;
  }

  // ============ 阶段 C：var = Σv̂²/n ============
  // <v̂²>_i = Beaver(v̂, v̂)（raw scale 2s，triple_shape(n) 第 1 份）。
  auto v2_result = beaver_mul_vec(vhat.data(), vhat.data(), ne, ctx, ctx.pool());
  if (v2_result.is_err()) {
    return Result<std::vector<Share>>::err(v2_result.error());
  }
  SecretVec v2_raw = std::move(v2_result.value());
  // Σv̂²（本地环加）→ ×q₁（raw scale 3s）→ trunc 2s 位 → <var>_i（scale s）。
  std::uint64_t sum_v2 = 0;
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    sum_v2 += v2_raw[i];
  }
  // SCL_WRAPAROUND: 环数乘（公开常数 q₁），有意环绕。
  auto var_result = trunc_scalar(sum_v2 * q1, 2 * s, ctx);
  if (var_result.is_err()) {
    return Result<std::vector<Share>>::err(var_result.error());
  }
  AdditiveShareZ64Plain var_share(scalar_vec(var_result.value()));  // 阶段 D 载体

  // ============ 阶段 D：Goldschmidt z → 1/σ（k = 10 轮，头注精度域声明） ============
  // 物料：单份 triple_shape(31)（[A(31); B(31); C(31)] 标量 triple 槽——头注
  // 账单：10 轮 × 3 槽 + σ 终乘 1 槽）。
  auto gold_acquire = ctx.pool().acquire(sharea::share::triple_material_type(),
                                         sharea::share::triple_shape(kGoldSlots));
  if (gold_acquire.is_err()) {
    return Result<std::vector<Share>>::err(gold_acquire.error());
  }
  const SecretVec& gold = gold_acquire.value().data;
  std::size_t gold_slot = 0;  // 槽游标（31 槽确定消费——池对账基础）

  // z₀ = 1.0（公开常数份额化：P0 持 2^s、P1 持 0——头注 D 节）。
  const bool is_p0 = (ctx.party_id() == 0);
  std::uint64_t z = is_p0 ? two_pow_s : 0;  // scale s

  // 每轮 z ← z·(3 − var·z²)/2 的份额版（头注公式；槽位 3/轮）：
  //   1) z²  = Beaver_slot(z, z)（raw scale 2s，不截断——下一步操作数）；
  //   2) u   = trunc(var·z², 2s)（raw 3s → scale s）；
  //   3) h   = trunc((3 − u)/2, 1)（P0 吸收公开常数 3·2^s 的份额代数）；
  //   4) z   = trunc(Beaver_slot(z, h), s)。
  for (std::size_t it = 0; it < kGoldIterations; ++it) {
    (void)it;  // 轮计数仅作文档锚（无轮相关分支）
    SecretVec z_vec = scalar_vec(z);

    // 1) z²（循环体内首个解包用 SCL_TRY——每轮循环体是独立作用域）。
    SCL_TRYN3(auto zsq_raw, beaver_mul_slot(z_vec.data(), z_vec.data(), gold, gold_slot, ctx));
    ++gold_slot;
    SecretVec zsq_vec = scalar_vec(zsq_raw);

    // 2) u = trunc(var·z², 2s)（同作用域第 2 处起手动解包）。
    auto u_mul = beaver_mul_slot(var_share.data(), zsq_vec.data(), gold, gold_slot, ctx);
    if (u_mul.is_err()) {
      return Result<std::vector<Share>>::err(u_mul.error());
    }
    ++gold_slot;
    auto u_tr = trunc_scalar(u_mul.value(), 2 * s, ctx);
    if (u_tr.is_err()) {
      return Result<std::vector<Share>>::err(u_tr.error());
    }
    const std::uint64_t u_i = u_tr.value();

    // 3) g = (3−u)·2^s 份额（scale s）：份额和 = 3·2^s − u_int（u_int 为 u
    //    的 scale-s 定点值）——P0 侧吸收公开常数 3·2^s、双方侧各持 −<u>_i
    //    （环代数：Σ_i(−<u>_i) = −u_int）。trunc 1 位后
    //    Σh = floor((3·2^s − u_int)/2) = (3−u)/2 · 2^s（1-ulp 内）。
    //    （先前的 −2·<u>_i + 6·2^s 写法使 Σg 翻倍——截断后 h = 3−u，
    //    迭代不动点移到 √(2/v)，输出产生 √2 增益且 v∈(2,3) 时 u 过冲
    //    越过 3 使 h 变负、z 逐轮翻号——已修正为与头注一致的单倍代数。）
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
      return Result<std::vector<Share>>::err(h_tr.error());
    }
    AdditiveShareZ64Plain h_share(std::move(h_tr.value()));

    // 4) z_new = trunc(Beaver_slot(z, h), s)。
    auto zh_mul = beaver_mul_slot(z_vec.data(), h_share.data(), gold, gold_slot, ctx);
    if (zh_mul.is_err()) {
      return Result<std::vector<Share>>::err(zh_mul.error());
    }
    ++gold_slot;
    auto z_tr = trunc_scalar(zh_mul.value(), s, ctx);
    if (z_tr.is_err()) {
      return Result<std::vector<Share>>::err(z_tr.error());
    }
    z = z_tr.value();
  }

  // σ = var·z 终乘（gold 最后一槽——头注账单的 31st 槽；σ 为协议规定的中间
  // 量：本实现不消费其值（y 的除法用 z₁₀ = 1/σ），但槽位按账单消耗以保证
  // 双方物料消费的确定性对账）。
  {
    SecretVec z_vec = scalar_vec(z);
    auto sigma_mul = beaver_mul_slot(var_share.data(), z_vec.data(), gold, gold_slot, ctx);
    if (sigma_mul.is_err()) {
      return Result<std::vector<Share>>::err(sigma_mul.error());
    }
    ++gold_slot;  // （31 槽全部消费——gold_slot == kGoldSlots 此处成立）
    (void)sigma_mul;  // σ 值不进入 y 路径（头注 D 节声明）
  }

  // ============ 阶段 E：y = v̂/σ·γ + β ============
  // p = trunc(Beaver(v̂, z₁₀), s)（= v̂/σ；triple_shape(n) 第 2 份）。
  // z 是标量份额——广播为 n 元素向量（份额化广播：每槽同值，份额和不变）。
  SecretVec z_broadcast(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    z_broadcast[i] = z;
  }
  auto p_mul = beaver_mul_vec(vhat.data(), z_broadcast.data(), ne, ctx, ctx.pool());
  if (p_mul.is_err()) {
    return Result<std::vector<Share>>::err(p_mul.error());
  }
  AdditiveShareZ64Plain p_q(std::move(p_mul.value()));
  auto p_tr = sharea::share::trunc_share(p_q, s, ctx.party(), ctx.pool());
  if (p_tr.is_err()) {
    return Result<std::vector<Share>>::err(p_tr.error());
  }
  AdditiveShareZ64Plain p_share(std::move(p_tr.value()));

  // q = trunc(Beaver(p, γ), s)（= v̂/σ·γ；triple_shape(n) 第 3 份）。
  // γ 消费指针：kShare 份额 或 server 明文（份额化视角 <γ>_server = γ——
  // 明文直接作本方"份额"用，两份之和 = γ + <γ>_client = γ ✓）。
  auto q_mul = beaver_mul_vec(p_share.data(), gamma_this, ne, ctx, ctx.pool());
  if (q_mul.is_err()) {
    return Result<std::vector<Share>>::err(q_mul.error());
  }
  AdditiveShareZ64Plain q_q(std::move(q_mul.value()));
  auto q_tr = sharea::share::trunc_share(q_q, s, ctx.party(), ctx.pool());
  if (q_tr.is_err()) {
    return Result<std::vector<Share>>::err(q_tr.error());
  }
  AdditiveShareZ64Plain q_share(std::move(q_tr.value()));

  // y = q + β（本地环加；β 同 γ 的明文/份额两形态语义）。
  SecretVec y(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    y[i] = q_share[i] + beta_this[i];
  }

  // VerifySession online 出口钩位（M3 直通）。
  Status vf = m_verify.finish_online(ctx);
  if (vf.is_err()) {
    return Result<std::vector<Share>>::err(vf.error());
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(y))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

BackendMeta LayerNormOtBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"layernorm", "ot"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。数据源：
  // benchmarks/results/bench_transformer.json（layernorm ot n=768：
  // online_bytes=99808, online_ns=423033；scl-bench/1.0，NCS aarch64）。
  // comm_online：每元素 99808/768 = 130 B ÷ 基线 32 B/元素（matmul-ot 64³）≈ 4.06。
  // lat_online：423033 ns ÷ 基准 345150 ns（matmul-ot 64³ online）≈ 1.23。
  m.cost.comm_online = 4.06;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 1.23;
  m.cost.lat_offline = 0.0;   // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7：SCL_REGISTER_BACKEND 只在 .cpp）----
SCL_REGISTER_BACKEND("layernorm", "ot", ::sharea::ops::backends::LayerNormOtBackend)
