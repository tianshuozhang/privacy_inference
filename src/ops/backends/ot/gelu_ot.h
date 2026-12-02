// ops/backends/ot/gelu_ot.h —— GELU-OT 后端（Beaver 多项式求值 M3 版）
// （development-plan.md §2.2 Transformer 算子 poly 路线、§6.4-1；任务书 M3-6.4-1）
//
// ============ 数学推导（分段结构的涌现式重构；系数本地 Python 拟合） ============
// 目标函数（tanh 近似型 GELU，development-plan §2.2 引用 SecFormer 路线的标准形式）：
//   G(x) = 0.5·x·(1 + tanh(u)),  u = √(2/π)·(x + 0.044715·x³)
// 分解（恒等分解，逐字验证）：G = 0.5·x + 0.5·E(x)，其中
//   E(x) = x·tanh(u(x))
// E 的奇偶性：u 是 x 的奇函数 ⇒ tanh(u) 奇 ⇒ x·tanh(u) 是**偶函数**。于是：
//   (a) x ≥ 2（u ≥ 1.95，tanh 饱和 ≈ 1）：E(x) ≈ x ⇒ G(x) ≈ x   【恒等段】
//   (b) x ≤ −2（u ≤ −1.95）：E(x) ≈ −x ⇒ G(x) ≈ 0                【零段】
//   (c) |x| < 2：E(x) = x·tanh(u(x)) 平滑过渡。
// 即任务书要求的"分段"以**偶函数饱和**形式涌现——无需比较原语选择段（Beaver+trunc
// 物料集内无 DCF 比较可用），这是本后端与"显式分段+段选择掩码"路线的关键差异
// （显式分段需要每段 2 次秘密比较，属 fss 后端路线；如实记录于报告）。
//
// E 的逼近（E 为偶 ⇒ E = H(x²)）：w = x² ∈ [0, 36]（|x| < 6 输入域），H(w) 在 w=0 处
// 有 √w 型分支点（tanh(√w) 的非解析性）——幂级数/幂基 Horner 在 w=36 端条件数灾难
// （本地 Python 实测：幂基系数 h_k 交替大幅震荡，Horner-in-w 截断误差被 36^k 放大至
// 完全淹没真值）。解法：**Chebyshev 基 Clenshaw 递推**（在 w∈[0,36] 上对 H(w) 做
// deg-12 Chebyshev 最小二乘拟合，全部基函数 |T_k| ≤ 1，条件数 O(1)，无幂基的灾难性
// 对消）：
//   H(w) ≈ Σ_{k=0..12} c_k·T_k(v),  v = w/18 − 1 ∈ [−1, 1]
//   T_0 = 1, T_1 = v, T_{k+1} = 2v·T_k − T_{k−1}
//   Clenshaw：b_k = c_k + (2v·b_{k+1}≫) − b_{k+2}；H = c_0 + v·b_1 − b_2
// 拟合残差（400001 点均匀网格实测）：max|H_err| = 2.5e-4 ⇒ max|G_err| ≤ 0.5·|x|·2.5e-4
// + 定点误差 ≈ 1.4e-4 全管线（含定点截断，本地 Python 全整数管线仿真实测 max err
// 1.38e-4（最终常量组：K = 3728270），预算 2^-6 = 1.56e-2，裕量 113×）。
//
// ============ 系数表（Chebyshev 基，域 [0,36]，s_H = 20 定点量化） ============
// 实数值（拟合：np.polynomial.chebyshev.Chebyshev.fit(w, H(w), 12, domain=[0,36])）：
//   c0 = +3.765582753  c1 = +2.645569644  c2 = −0.584293132
//   c3 = +0.262465117  c4 = −0.136754941  c5 = +0.071587822
//   c6 = −0.035785488  c7 = +0.016755362  c8 = −0.007349658
//   c9 = +0.003012255  c10 = −0.001183965 c11 = +0.000418936
//   c12 = −0.000153429
// s_H = 20 量化（round(c_k·2^20)，代码内 kGeluChebCoefs）：
//   3948500, 2774081, −612676, 275215, −143398, 75065, −37524, 17569,
//   −7707, 3159, −1241, 439, −161
//
// ============ 定点管线（全环 Z_{2^64}，s = 14 输入域；各步 scale 记账） ============
// 记号：x14 = x 的定点份额（scale 14）；SS = 20（本后端的多项式求值精度位）。
//   1. w = trunc(x·x, 14)：w14（scale 14；Beaver 乘法 #1）。|w| ≤ 36 ⇒ w_int ≤ 2^19.2。
//   2. v = K·w − 2^SS（scale SS=20；K = round(2^(SS−1+1)/18)?? 见下）：v ∈ [−2^SS, +2^SS]
//      对应实数 v_real = w/18 − 1 ∈ [−1, 1]。K 的取法：v_int = trunc(w·K, ?) —— 实现为
//      公开常数乘 + trunc：v = trunc((w14 · K) >> 20) ... 精确记账见 .cpp 注释；
//      K = round(2^26/18) = 3728270（scale 26：w(scale14)·K(scale26) → scale 40 →
//      trunc 20 → scale 20；一次公开常数乘 = 本地 free，trunc 走 trunc_share）。
//      截断误差 ≤ 2^-20（对 v），经 |dH/dv| ≤ ~7.4 的传播 ⇒ H 误差 ≤ 7.2e-5 ✓。
//   3. Clenshaw 12 步（Beaver 乘法 #2..#13，每步 1 次秘密×秘密乘法 2v·b：
//      秘密乘 v（scale 20）× b（scale 20）→ scale 40 → trunc 20 → scale 20）。
//      中间量界（本地仿真实测）：|b| ≤ 8.3 ⇒ b_int ≤ 2^23；|2v·b| ≤ 2·2^20·2^23 = 2^44.2
//      （环 headroom 62 bit，余 17 bit）✓。
//   4. E = c_0 + v·b_1 − b_2（scale 20；v·b_1 是步骤 3 已算出的量？——否，Clenshaw 收尾
//      的 v·b_1 需第 14 次 Beaver 乘法）。|E| ≤ 6 ⇒ E_int ≤ 2^22.6 ✓。
//   5. G = trunc((x14 ≪ 6) + E, 1)：x 升 scale 至 20（公开常数乘 ≪6，free），
//      与 E 相加后 trunc 1（0.5 系数吸收：G = 0.5·(x + E)）→ 输出 scale 20。
//      注意：本后端输出 scale 与输入 scale 不同（20 vs 14）——**输出头注声明**：
//      y20 = G·2^20（GELU 输出重缩放到 SS=20）。调用链消费方按 scale 20 解释。
//      （简化声明：升 scale 输出避免一次额外 trunc；下游若需 scale 14 自行 trunc。
//      如实记录于报告"未尽事项"——与 relu 后端"同域输出"约定的偏差。）
//
// Beaver 乘法物料：13+1 = 14 次秘密×秘密乘法/元素（x·x 1 次 + Clenshaw 12 次 + v·b_1
// 1 次），全部逐元素 dealer-Beaver（share/triple.h make_triple_pair 契约，sim/部署侧
// dealer 生成入池；协议同 relu_fss.cpp 步骤 4：e = x−A、f = y−B 交换，
// <z>_i = <C>_i + e·<y>_i + f·<x>_i − i·e·f）。
// trunc 物料：每元素 trunc 14 次（乘法重缩放 13 + v 的 K 乘截断 1）——
// share::trunc_share（truncation.h，pool 物料 trunc_material_type(s)，
// 测试侧 sim.h dealer_put_trunc 入池）。
//
// ============ 输入域（头注强制声明） ============
//   |x| < 6（s=14 定点，|x_int| < 6·2^14 = 2^16.6 ≪ 2^62 headroom 域 ✓）。
//   超域行为：w > 36 ⇒ v > 1 ⇒ Chebyshev 递推越界，结果未定义（无错误码检查——
//   域保证归量化工具/调用方，同 quantize.h 的 headroom 入口检查分工）。
//
// 注册：SCL_REGISTER_BACKEND("gelu", "ot", ...)（cpp 尾）；meta = kSemiHonest + kPlain。
// 依赖：零 crypto 直依赖（同 matmul_ot M1 版——Beaver+trunc 物料全经 MaterialPool）。
#ifndef SHAREA_OPS_BACKENDS_OT_GELU_OT_H_
#define SHAREA_OPS_BACKENDS_OT_GELU_OT_H_

#include <cstddef>
#include <cstdint>

#include "registry/backend.h"
#include "ops/verify_session.h"  // VerifySession 直通预留（M4 注入点）
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// GeluOtBackend：("gelu", "ot") 后端（Beaver 多项式求值版，协议/推导见上）。
//
// 生命周期：工厂构造 → bind(&GeluParams)（n）→ offline（池预检）→
// online（可多次：每次消耗 14 份 triple + 14 份 trunc 物料/元素。
// **线程契约**：一个实例属一方的一个调用线程（两方各持各的实例）。
class GeluOtBackend final : public IBackendKernel {
 public:
  GeluOtBackend() noexcept = default;
  ~GeluOtBackend() override = default;
  GeluOtBackend(const GeluOtBackend&) = delete;
  GeluOtBackend& operator=(const GeluOtBackend&) = delete;

  // 参数绑定（params -> const std::uint32_t*（元素数 n）——与 relu 系后端同约定；
  // bind 内拷贝）。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（延迟语义同 matmul-ot：库存不足 online 首报 shortage）。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：头注管线步骤 1-5。输入契约：args[0] = x（kShare，n 元素，
  // |x| < 6 域）。输出：G·2^SS 的份额（SS = 20，输出 scale 声明见头注步骤 5）。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                  std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_n = 0;
  unsigned m_scale = 0;  // 定点 s（ctx.scale 记录；输入 scale，输出 scale = kGeluScaleH）
  sharea::ops::VerifySession m_verify;  // 验证会话（M3 直通；M4 交互校验注入点）
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_GELU_OT_H_
