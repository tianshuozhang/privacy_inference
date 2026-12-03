// ops/backends/ot/ln_fused_ot.h —— LayerNorm-Fused-OT 后端（M3-6.4-3 算子融合
// BLB 路线：matmul → LayerNorm 融合；development-plan.md §2.2 融合 BLB 路线）
//
// ============ 融合语义声明（如实，任务书要求"头注写清楚融合语义与省了什么"） ============
// 分步链（matmul_ot + 截断 + layernorm_ot 两 kernel）的调用形态：
//   <x·W>_i = matmul_ot(x, W)（raw scale 2s 环积份额）→ 调用链对每行做
//   share::trunc_share(s) 重缩放得 <Y>_i（scale s）→ 壳边界 Share 打包 →
//   壳边界解包 → layernorm_ot(Y, γ, β) → <y>_i。
// 本融合后端把 matmul 段与 LayerNorm 段并入同一 kernel：
//   1. **省掉中间 share 的类型擦除往返**：分步链 matmul 输出 → Share（erased
//      打包/SecretVec 拷贝）→ trunc → Share → LayerNorm 输入解包，共 2 次
//      打包+2 次解包 + 4 次 SecretVec 拷贝（M·N 元素级）；融合版全程
//      SecretVec 域直传，零 erased 打包；
//   2. **省掉中间重编码通信轮**：分步链 matmul（1 轮 e/f）+ trunc（1 轮 c_i
//      互发 ×M 行）+ LayerNorm（多轮），融合版 matmul 段 Beaver 1 轮后，
//      **matmul 的 raw 输出份额直接作为 LayerNorm 段统计输入**（不截断到
//      scale s 的中间份额对象、不经 Share 边界）——省的是"中间结果的
//      share↔Share 重编码 + 池往返"，不是 Beaver/trunc 通信轮本身（见 3）；
//   3. **如实声明（不夸大）**：本融合省的是环节 1/2 的重编码/打包开销与
//      kernel 边界校验，**协议通信轮本身并未减少**——matmul 的 Beaver 1 轮、
//      重缩放 trunc 的 1 轮/行、LayerNorm 的统计/开方轮次与分步链相同
//      （数量级口径：在线通信量 ~= 分步链的 matmul + trunc + LN 段之和，
//      差值 = 0；收益在 share↔密文/share↔Share 转换环节的消除——BLB 路线
//      的"LNS 线性段边界不转换"最低配落地。真正省通信轮的融合（把 μ 的
//      Beaver 槽与 matmul 的 e/f 合轮、跨行批截断合轮）是 M3+ 的下一级）。
//
// ============ 协议（M 行独立 LN；定点 s = ctx.scale()，默认 14） ============
// 记 u_i = x_i·W（第 i 行 1×K · K×N 的 matmul 原始环积，raw scale 2s），
// U_i = u_i / 2^s（scale s 的定点行）。
// 输入：args[0] = x（kShare M·K）；args[1] = W（kShare 或 server kLocalPlain
// K·N——client 侧 kLocalPlain 显式拒绝，对齐 matmul_ot）；args[2] = γ、
// args[3] = β（kShare 或 server kLocalPlain N 元素——client 侧拒绝，对齐
// layernorm_ot；server kLocalPlain 时份额化视角 <γ>_server = γ、其余 0）。
//
// 阶段 1（matmul 段，Beaver 矩阵版 1 轮）：对全 M×K·K×N 一次 Beaver：
//   <u>_i = <C>_i + e·<W>_i + <x>_i·f − i·(e·f)（u = x·W raw scale 2s；
//   协议同 matmul_ot 步骤 1-4——物料 triple_matmul_shape(M, K, N)）。
// 阶段 2（行重缩放段，逐行截断）：每行 i：<U_i>_j = trunc(u_ij, s)
//   （trunc_share；share 域直传到阶段 3——不经 Share 边界，融合点本体）。
// 阶段 2b（可选，Goldschmidt 精度带预缩放——bind 参数 prescale_bits = k > 0
//   时激活）：U 行份额再截 k 位（等价预缩放 α = 2^-k），行 var(U) 按 4^-k
//   落回精度带 [0.02, 2.9]；LN 缩放不变性 ⇒ 输出实数值不变（"公开预缩放
//   组合规则"内建化——替换调用方的链级手动 trunc 配平）。k = 0 零开销直通。
// 阶段 3（LayerNorm 段，逐行 = layernorm_ot 协议 A-E 原样）：μ_i/var_i/
//   Goldschmidt z → 1/σ（k = 10 轮）/y_i = v̂/σ·γ + β。
//
// Goldschmidt 精度域声明：同 layernorm_ot.h 头注逐字口径——声明精度带
// var ∈ [0.02, 2.9]（每行 U 值 O(1)、n = N ≥ 2 前提）；**var 超带时的公开
// 预缩放组合规则已内建为 bind 参数 prescale_bits = k（α = 2^-k，var 按
// 4^-k 落带；k = ceil(log4(var_hi/2.9))，server 侧 W 为 LocalPlain 可见可
// 自动算档——bert_base.cc 头注的档位公式）**；拒绝域（k 不足时 var ≥ 3
// 的 σ 翻号）归调用方档位估计保证。
//
// ============ 物料账单（每次 online 消耗；dealer/测试 agent 按此入池） ============
//   triple_material_type(), triple_matmul_shape(M, K, N)    × 1   [matmul 段]
//   triple_material_type(), triple_shape(N)                   × 3M  [逐行 v̂² / p / q
//                                                               的 Beaver 向量乘]
//   triple_material_type(), triple_shape(31)                  × M   [逐行阶段 D 的
//                                                               31 标量 triple 槽]
//   trunc_material_type(s),  shape(N) × M   [matmul 段输出重缩放（每行）]
//   trunc_material_type(s),  shape(1) × 11M [μ / 每轮 z_new（10 轮）]
//   trunc_material_type(s),  shape(N) × 2M  [p / q 的向量截断]
//   trunc_material_type(2s), shape(1) × 11M [var（2s 位截断）+
//                                             每轮 u = trunc(var·z², 2s)]
//   trunc_material_type(1),  shape(1) × 10M [每轮 h = trunc((3−u)/2, 1)]
//   **prescale_bits = k > 0 时追加**：trunc_material_type(k), shape(N) × M
//                                             [阶段 2b 逐行预缩放截断]
//
// ============ 正确性（份额代数） ============
// matmul 段/trunc 段/LN 段分别逐字沿用 matmul_ot / share::trunc_share /
// layernorm_ot 的已验证协议（各头注正确性节）；融合点（阶段 2→3 的 share 域
// 直传）是同一份额对象的原地传递，代数不变量 <U_i>_0 + <U_i>_1 = U_i 保持。
// 数值域：测试输入 |x|、|W|、|γ|、|β| 有界 O(1)（测试域声明）；headroom
// 推导同 layernorm_ot（v̂²·q₁ 峰值 ~2^42 ≪ 2^62；s ≤ 30）。
//
// CT 声明（§4.1）：全部分支仅依赖公开元数据（kind/角色/party_id/公开参数
// M/K/N/s/prescale_bits）——SCL_CT_PUB 语义；份额循环直线无分支。
//
// 注册：SCL_REGISTER_BACKEND("lnfused", "ot", ...)（cpp 尾）；
// meta：SecurityLevel = kSemiHonest、auth_compat = kPlain。
// VerifySession：online 首尾 begin/finish_online 透传（M4 校验注入点）。
#ifndef SHAREA_OPS_BACKENDS_OT_LN_FUSED_OT_H_
#define SHAREA_OPS_BACKENDS_OT_LN_FUSED_OT_H_

#include <cstddef>
#include <cstdint>

#include "ops/verify_session.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// LayerNormFusedOtBackend：("lnfused", "ot") 后端。
//
// 生命周期：工厂构造 → bind(&LnFusedParams)（壳调用；M/K/N ≥ 1 且 N ≥ 2——
// N=1 时 v̂ ≡ 0 除零域，构造期拒绝；prescale_bits ∈ [0, 12]——超域拒绝）→
// offline（池预检 + 记录 scale）→ online（可多次：每次消耗头注物料账单一份）。
// 线程契约：一个实例属一方的一个调用线程。
class LayerNormFusedOtBackend final : public IBackendKernel {
 public:
  LayerNormFusedOtBackend() noexcept = default;
  ~LayerNormFusedOtBackend() override = default;
  LayerNormFusedOtBackend(const LayerNormFusedOtBackend&) = delete;
  LayerNormFusedOtBackend& operator=(const LayerNormFusedOtBackend&) = delete;

  // 参数绑定（params -> const LnFusedParams*；bind 内拷贝）。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（延迟语义同 matmul-ot）+ 记录 ctx.scale()。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：头注协议。输入契约：args[0] = x（kShare M·K）；args[1] = W
  // （kShare 或 server kLocalPlain K·N）；args[2] = γ、args[3] = β
  // （kShare 或 kLocalPlain N 元素——仅 server）。
  // 返回：单元素 vector{y 份额（M·N 元素，行主序，scale s）}（近似值——
  // Goldschmidt 精度带见头注，对拍须带容差）。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                 std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_m = 0;
  std::uint32_t m_k = 0;
  std::uint32_t m_n = 0;
  std::uint32_t m_prescale = 0;  // 精度带预缩放位数 k（bind 记录；0 = 不缩放）
  unsigned m_scale = 0;  // 定点 s（offline 记录）
  VerifySession m_verify;
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_LN_FUSED_OT_H_
