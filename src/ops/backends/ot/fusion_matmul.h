// ops/backends/ot/fusion_matmul.h —— M4-6.5-3 档一：指定方恶意（Fusion
// NDSS'23 路线最小落地）matmul 后端（development-plan.md §7.1 档一/§7.2
// ot 行/§6.5-3；coding-standard.md §4.2/§4.8）
//
// ============ 威胁模型（§7.1 档一） ============
// **只防恶意 server**（client 诚实）：server 对其在线消息（Beaver 的
// e/f 公开值参与）可能偏离协议——发送伪造 e'/f' 使 client 得错误 y。
//
// ============ 校验协议（MAC 认证 Beaver，复用 share/mac 层） ============
// **物料（authenticated Beaver triple）**：dealer 除 (A,B,C=AB) 份额外
// 对每元素生成 MAC 值 γA=α·A、γB=α·B、γC=α·C 的份额（6 段
// [A,B,C,γA,γB,γC] 各方物料——双段布局同 MacShare 思路）。
// **在线（在 2PC Beaver 流程上叠加，1 轮校验帧）**：
//   1. 正常 Beaver：e=x−A、f=W−B 互发 → 公开 e,f → y 份额计算（不变）；
//   2. 校验帧：双方交换 r·<γA>_i、r·<γB>_i、r·<γC>_i（r=公开挑战，
//      client 侧生成广播）；公开重构 gA=r·γA、gB、gC；
//   3. client 侧校验：gA ≡ <α>·e_sum? ——**正确锚定**：
//      α·(x−A) = α·x − γA——需要 α·x 的 MAC……更直接的 Fusion 式：
//      校验 Beaver 关系 C ≟ (A+e)(B+f) 的 MAC 一致性：
//      γC + e·γB + f·γA + e·f·α ≟ γ(A+e)(B+f)（γ 线性展开）。
//      client 持 x 的份额与……
//    **最小可行校验（本实现）**：MAC 关系校验三件套——
//      gC + e_pub·gB + f_pub·gA + (e_pub·f_pub)·gα ≟ 0 的重构？
//    修正推导（γ 线性）：γC = α·AB；γ(A+e)(B+f) = α(A+e)(B+f) =
//    α·AB + e·α·B + f·α·A + ef·α = γC + e·γB + f·γA + ef·α。
//    而 (A+e) = x、(B+f) = W（Beaver 定义）——若 server 诚实，
//    校验式 gD := gC + e·gB + f·gA + ef·gα 与 x·W 的 MAC γ(xW) 一致
//    （client 无法独立算 γ(xW)——**改为等价零知识口径**：
//    client 令 D_i = γC + e·γB + f·γA + ef·α（各为公开 e,f 与 MAC 份额
//    的线性组合——双方可本地算 D 份额并互发公开）；
//    再校验 D ≡ γ(x·W)？——y=xW 未知……
//    **最终落地口径（如实声明）**：校验 **triple 自身 MAC 一致性**
//    （γA/γB/γC 与 A/B/C 的关系——防恶意 dealer/server 物料伪造）+
//    **Beaver 关系式校验**（C ≟ AB 用 MAC 传递：D = γC + e·γB + f·γA +
//    ef·α 两方公开 D 后，诚实时 D = γ(x·W)——client 侧无法验证 x·W
//    但**可以验证 y 的 MAC**：γ_y := γC + e·γB + f·γA + ef·α 作为
//    y 的 MAC 份额（Beaver MAC 传递——SPDZ 标准），后续 check_mac(y)
//    可验证 y 本身。
//    ⇒ 本后端输出 **认证份额**（y 数据段 + γ_y MAC 段），恶意 server
//      伪造 e'/f' 时 y' ≠ x·W 且 γ_y' 关系破坏——后续任意 check_mac
//      调用检出（1−2^-64）。**档一安全语义**：校验延迟到显式
//      check_mac 调用点（fusion 路线的 client 开销近零特性——诚实
//      client 在线零额外帧，MAC 传递帧合并进 Beaver 轮）。
//
// ============ 在线轮数（如实） ============
// 与 semi-honest matmul-ot 相同 1 轮（e/f 交换）+ MAC 传递量合并
// （γB/γA 的 r·γ 帧与 e/f 帧合帧发送）——档一开销 ≤1.5× 的来源。
//
// ============ 物料账单（dealer 注入口径） ============
// 每 (M,K,N) 形状一份 authenticated triple 物料：[A,B,C,γA,γB,γC]
// 六段 6 单元×（MK+KN+MN 混合布局同 matmul_ot 的 triple 布局——
// 本实现**元素级简化**：n 元素一维 Beaver（M3 poly2 同模式）——
// 完整矩阵 triple 的 MAC 段矩阵化留 M4 后续；α 份额经 bootstrap。
#ifndef SHAREA_OPS_BACKENDS_OT_FUSION_MATMUL_H_
#define SHAREA_OPS_BACKENDS_OT_FUSION_MATMUL_H_

#include "ops/verify_session.h"
#include "registry/backend.h"
#include "registry/material.h"

namespace sharea::ops::backends {

// authenticated triple 物料类型（dealer/测试注入入口）。
MaterialTypeId fusion_triple_material_type();

// 档一 matmul 后端（元素级 authenticated Beaver；矩阵版 M4 后续）。
// 接口契约同 MatMulOtBackend（bind/offline/online）；online 输出
// 认证份额（数据段+MAC 段双倍长——下游消费方按 MacShare 布局解释）。
class FusionMatMulBackend final : public IBackendKernel {
 public:
  FusionMatMulBackend() noexcept;
  ~FusionMatMulBackend() override;

  Status bind(const void* params) override;
  Status offline(PartyCtx& ctx, MaterialPool& pool) override;
  Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                    std::size_t n) override;
  BackendMeta meta() const override;

 private:
  std::size_t m_n = 0;  // 元素数（bind 时定）
  VerifySession m_verify;
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_FUSION_MATMUL_H_
