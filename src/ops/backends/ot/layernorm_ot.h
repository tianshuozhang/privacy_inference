// ops/backends/ot/layernorm_ot.h —— LayerNorm-OT 后端（Beaver + Goldschmidt 开方）
// （development-plan.md §2.2 Transformer 算子"LayerNorm（Goldschmidt 开方）"、§6.4-1）
//
// ============ 协议（单向量 y = LayerNorm(x)，n = 特征维，定点 s = ctx.scale()） ============
// 输入：args[0] = x（kShare，n 元素）；args[1] = γ、args[2] = β（kShare 或 server
// kLocalPlain——**client 侧 kLocalPlain 显式拒绝**（对齐 matmul_ot 的 W 形态处理：
// server 持权重的 2PC 主轴，client 传 LocalPlain 是明文泄露级编排错误）；
// server kLocalPlain 时份额化视角 <γ>_server = γ、<γ>_client = 0）。
//
// 阶段 P（可选，Goldschmidt 精度带预缩放——bind 参数 prescale_bits = k > 0
// 时激活）：x 份额先截 k 位（trunc_share，等价预缩放 α = 2^-k），行 var 按
// 4^-k 落回精度带 [0.02, 2.9]；LN 对输入缩放不变 ⇒ 输出 y 实数值不变。
// 这是头注"Goldschmidt 精度域声明"的公开预缩放组合规则**内建化**——调用方
// 原需手动链级 trunc 的配平改为 bind 参数（公开值，无 CT 约束）。k = 0
// （默认）零开销直通。
//
// 阶段 A（μ）：//   <Σx>_i 本地求和（环加）→ ×公开常数 q₁ = floor(2^s/n)（定点 1/n 量化，
//   scale 2s）→ trunc s 位 → <μ>_i（scale s）。
// 阶段 B（v̂）：<v̂>_i = <x>_i − <μ>_i（本地环减）。
// 阶段 C（var）：
//   <v̂²>_i = Beaver(v̂, v̂)（逐元素，raw scale 2s）→ 本地求和 → ×q₁（scale 3s）
//   → trunc 2s 位 → <var>_i（scale s，= Σv̂²/n）（截断位数 = 3s − s = 2s——
//   归 trunc(2s) 桶，物料键按 trunc_material_type(2s) 计）。
// 阶段 D（Goldsmidt 开方，全部标量份额运算，Beaver 乘法）：
//   z₀ = σ̂ = 1.0（公开常数 2^s 份额化：P0 持 2^s、P1 持 0）；
//   每轮（共 k = 10 轮 = 6 轮 σ 路径 + 4 轮 1/σ 精化）：
//     z²  = Beaver(z, z)（raw scale 2s，不截断——作为下步操作数）；
//     w   = Beaver(var, z²)（raw scale 3s）→ trunc 2s 位 → u（scale s，u = var·z²）；
//     g   = (3−u)·2^s 的份额（P0 吸收公开常数 3·2^s、双方各持 −<u>_i）
//           → trunc 1 位 → h（scale s，h = (3−u)/2）；
//     z   = trunc(Beaver(z, h), s)（scale s）——即 z ← z·(3−v·z²)/2 的份额版。
//   6 轮后：σ = trunc(Beaver(var, z), s)（var·z = √var；任务书规定的 σ 路径
//   产物——y 的除法用 4 轮精化后的 z₁₀ = 1/σ，σ 为协议规定的中间量）。
//   10 轮后：inv_σ = z₁₀ ≈ 1/√var = 1/σ。
// 阶段 E（y = v̂/σ·γ + β）：
//   p  = trunc(Beaver(v̂, inv_σ), s)（scale s，= v̂/σ）；
//   q  = trunc(Beaver(p, γ), s)（scale s，= v̂/σ·γ）；
//   <y>_i = q + <β>_i（本地环加）。
//
// ============ Goldschmidt 精度域声明（如实，任务书要求） ============
// 迭代 z ← z·(3−v·z²)/2 是 1/√v 的牛顿迭代（u := v·z² 时 u ← u(3−u)²/4，
// u=1 为三阶收敛不动点）。z₀ = σ̂ = 1.0（公开常数）下：
//   - 收敛域：v ∈ (0, 3)（u₀ = v；u ∈ (0,3) 时 u₁ ≤ 1、h 恒正、z 保号）；
//   - 声明精度带：**var ∈ [0.02, 2.9]**（≈ std ∈ [0.14, 1.71]）下 10 轮后
//     1/σ 相对误差 ≤ ~0.3%（带边缘最差；带内三阶收敛快速到 1e-4 级）；
//     截断噪声（每轮 2 次 1-ulp floor）累积 ~1e-3 量级已计入。
//   - var ≥ 3：z 变负（h < 0）→ σ 符号翻转，**拒绝域**（调用方保证）；
//     var ≤ 0.02：收敛不足（u 每轮仅 ×2.25 增长）。
//   - 任务书测试域 var ∈ [0.01, 100] 的覆盖方式：**公开预缩放组合规则**——
//     LayerNorm 对输入缩放不变（x → αx 时 v̂、σ 同缩放、y 不变），调用方可用
//     公开常数 α 预缩放 x 把 var 落入 [0.02, 2.9] 精度带（如 var=100 →
//     α=1/6 → var'≈2.78），输出不受影响。**本后端已内建该规则：bind 参数
//     prescale_bits = k ⇔ α = 2^-k（var 按 4^-k 落带，k = ceil(log4(var/2.9))，
//     k = 0 即 var 已落带）——真实权重 var 超带时调用方按明文权重分布离线
//     估计 var 档位选 k（server 侧 W 为 LocalPlain 可见，可自动算档）**。
//     var≈0（常向量）是除零域，排除。
//   - M3+ 改进路径（如实声明）：A2B 位分解归一化 z₀（share/convert 的
//     edBits）可全域收敛，未在本版实现（正确性优先、测试域受限声明）。
//
// ============ 物料账单（每次 online 消耗；dealer/测试 agent 按此入池） ============
//   triple_material_type(), triple_shape(n)     × 3   [v̂² / p / q 的 Beaver 向量乘]
//   triple_material_type(), triple_shape(31)    × 1   [阶段 D：10 轮 × 3 Beaver 槽
//                                                     + σ 终乘 1 槽 = 31 个标量
//                                                     triple 槽，布局 [A(31); B(31); C(31)]]
//   trunc_material_type(s),  shape(1) × 11  [μ / 每轮 z_new（10 轮）]
//   trunc_material_type(s),  shape(n) × 2   [p / q 的向量截断]
//   trunc_material_type(2s), shape(1) × 11  [var（Σv̂²·q₁ raw scale 3s 的
//                                             2s 位截断）+ 每轮 u = trunc(var·z², 2s)]
//   trunc_material_type(1),  shape(1) × 10  [每轮 h = trunc((3−u)/2, 1)]
//   **prescale_bits = k > 0 时追加**：trunc_material_type(k), shape(n) × 1
//                                             [阶段 P 预缩放截断（每 online 1 份）]
//
// ============ 正确性（份额代数，逐条） ============
// Beaver 乘法（share/triple.h 契约）：<a·b>_i = <C>_i + e·<b>_i + f·<a>_i − i·e·f，
// e = a−A、f = b−B 公开——两份之和 = C + e·b + f·a − e·f = a·b ✓。
// 定点链：μ_int = floor(Σx_int·q₁/2^s) ≈ Σx_real/n（1-ulp 内）；
// var_int = floor(Σv̂²_int·q₁/2^{2s}) ≈ Σv̂²_real/n；
// σ = var·z（z → 1/√var）→ √var；y = (v̂·z)·γ + β（z → 1/σ）✓。
// 数值域：测试输入 |x_signed| = O(1)（headroom：v̂²·q₁ 峰值 ~2^42 ≪ 2^62；
// z ≤ 1/√0.02 ≈ 7.07 → z_int ≤ 2^17；z²_int ≤ 50·2^28 = 2^34；var·z² raw
// ≤ 2^50——全部满足截断协议 |x| < 2^62 前置）。s ≤ 30（2s ≤ 60 headroom）。
//
// CT 声明（§4.1）：全部分支仅依赖公开元数据（kind/角色/party_id/公开参数
// n/s/prescale_bits）——SCL_CT_PUB 语义；份额循环直线无分支。无秘密参与分支。
//
// 注册：SCL_REGISTER_BACKEND("layernorm", "ot", ...)（cpp 尾）；
// meta：SecurityLevel = kSemiHonest、auth_compat = kPlain。
// VerifySession：online 首尾 begin/finish_online 透传（M4 校验注入点）。
#ifndef SHAREA_OPS_BACKENDS_OT_LAYERNORM_OT_H_
#define SHAREA_OPS_BACKENDS_OT_LAYERNORM_OT_H_

#include <cstddef>
#include <cstdint>

#include "ops/verify_session.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// LayerNormOtBackend：("layernorm", "ot") 后端。
//
// 生命周期：工厂构造 → bind(&LayerNormParams)（壳调用）→ offline（池预检 +
// 记录 scale）→ online（可多次：每次消耗头注物料账单一份）。
// 线程契约：一个实例属一方的一个调用线程。
class LayerNormOtBackend final : public IBackendKernel {
 public:
  LayerNormOtBackend() noexcept = default;
  ~LayerNormOtBackend() override = default;
  LayerNormOtBackend(const LayerNormOtBackend&) = delete;
  LayerNormOtBackend& operator=(const LayerNormOtBackend&) = delete;

  // 参数绑定（params -> const LayerNormParams*；bind 内拷贝；n ≥ 2——n=1 时
  // v̂ ≡ 0、var ≡ 0 是除零域，构造期拒绝；prescale_bits ∈ [0, 12]——超域拒绝）。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（延迟语义同 matmul-ot：dealer 物料由 sim/部署侧入池，
  // 不足不在此报错——online 首报 kMaterialShortage）+ 记录 ctx.scale()。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：头注协议。输入契约：args[0] = x（kShare n 元素）；
  // args[1] = γ、args[2] = β（kShare n 元素，或 kLocalPlain n 元素——仅 server）。
  // 返回：单元素 vector{y 份额（n 元素，scale s）}（近似值——Goldschmidt
  // 精度带见头注，对拍须带容差）。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                 std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_n = 0;
  std::uint32_t m_prescale = 0;  // 精度带预缩放位数 k（bind 记录；0 = 不缩放）
  unsigned m_scale = 0;  // 定点 s（offline 记录）
  VerifySession m_verify;
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_LAYERNORM_OT_H_
