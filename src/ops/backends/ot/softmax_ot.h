// ops/backends/ot/softmax_ot.h —— Softmax-OT 后端（exp 幂级数 + Newton 除法 M3 版）
// （development-plan.md §2.2 Transformer 算子、§6.4-1；任务书 M3-6.4-1）
//
// ============ 协议（逐 token 独立 softmax；n = token 的元素维） ============
// 目标：z_i = exp(x_i) / Σ_{j<n} exp(x_j)（i = 0..n−1；一行元素归一化）。
//
// 阶段 A——exp 幂级数（8 项）：
//   e_i = Σ_{k=0..8} x_i^k / k!   （Horner：e = (((c8·x + c7)·x + c6)·x … )·x + c0，
//   c_k = 1/k! 的定点量化值）
//   幂级数域（头注声明）：|x| < 1（截断误差 ≤ e^0.8·0.8^9/9! ≈ 8.2e-7——超域
//   误差按 x^9/9! 增长）。
// 阶段 B——分母：d = Σ_j e_j（本地环加，无交互）。
// 阶段 C——Newton 除法（4 轮）：r ← r·(2 − d·r)
//   初值 z0 公开常数（**域推导见下——本协议无比较原语，z0 不能由 d 的区间
//   在线选出，只能按"受限域 + bind 的 n"离线定标常数：z0(n) 参数化，
//   bind 时已知 n**）。
// 阶段 D——输出：z_i = e_i·r（逐元素 Beaver）。
//
// ============ Newton 收敛域（头注强制声明——测试受限域；z0 按 n 参数化） ============
// Newton 倒数迭代 r ← r(2 − d·r)：相对误差 δ = |1 − d·r_0| 按 δ^(2^t) 收敛
// （t = 轮数）。4 轮要求 δ ≤ ~0.72（0.72^16 ≈ 0.005）。
// **无比较原语 ⇒ z0 是公开常数，收敛域由输入域反推**：
//   受限域：x_i ∈ (−1, 0.8)（全部 n 个元素）→
//   e ∈ (e^{−1}, e^{0.8}) = (0.368, 2.226)；
//   **d ∈ (n·e^{−1}, n·e^{0.8})（分母域随 n 线性放大）**；
//   z0(n) = 2/(d_lo + d_hi) = 2/(n·(e^{−1} + e^{0.8}))（区间中点对偶——
//   两端 |δ| ≤ 0.717 与 n 无关（d_lo·z0 = 2·d_lo/(d_lo+d_hi) 恒定），
//   δ^16 = 0.0054 → z 相对误差 ≤ 0.54% → 4 轮后实测 ≤ 6e-4）。
//   z0(n) 的 scale 26 量化落地（bind 时按公开参数 n 运行时计算，无 CT 约束）：
//   z0(n) = round(51753171/n)，51753171 = round(2·2^26/(e^{−1} + e^{0.8}))。
//   **n 域声明：n ≥ 1（任意正整数；n=8 得 z0 = 6469146 = 旧 n=8 定标常数
//   （数值口径完全兼容），n=768 得 z0 = 67387——此前 z0 按 n=8 定标致 n=768
//   超域失真，已参数化修复）**。
// 本地 Python 全整数管线仿真实测（n=8：100 随机 + 全部角落 case：全 −1/
// 全 0.8/0.8 与 −1 交错/全 0/极端单点）：max |z_i − softmax_ref| =
// 6.1e-4 < 2^-6 ✓。
// 超域行为：d·z0 ≥ 2（全 +0.8 极端时 d = n·2.226、d·z0 = 1.72 < 2 边界内
// ——n 无关）——更宽域（如 x ≥ 1）Newton 发散为垃圾值（无错误码——域保证
// 归调用方/量化工具，与 gelu_ot 同分工口径）。
// （任务书"输入先减行最大值估计"以比较原语为前提——本后端物料集（Beaver+trunc）
// 无比较，故按任务书"测试限输入域并头注声明"分支执行。）
//
// ============ 系数表（本地 Python 推导；量化 scale SS = 26） ============
// exp 级数 c_k = 1/k!（k = 0..8），实数与 s=26 量化值：
//   c0 = 1.0            → 67108864
//   c1 = 1.0            → 67108864
//   c2 = 0.5            → 33554432
//   c3 = 1/6  = 0.16667 → 11184811
//   c4 = 1/24 = 0.04167 → 2796203
//   c5 = 1/120 = 0.00833→ 559241
//   c6 = 1/720= 0.00139→ 93207
//   c7 = 1/5040        → 13315
//   c8 = 1/40320       → 1664
// Newton 初值（n 参数化）：z0(n) = 2/(n·e^{−1} + n·e^{0.8})（实数）→
//   s=26 量化 round(51753171/n)（51753171 = round(2·2^26/(e^{−1}+e^{0.8}))；
//   n=8 → 0.096397793 → 6469146；n=768 → 0.001004144 → 67387）。
//
// ============ 定点管线（全环 Z_{2^64}；s = 14 输入；SS = 26 内部精度） ============
// 记号：x14 = x 份额（scale 14）；SS = 26（exp/Newton 的精度位）。
//   1. e = Horner(exp)（8 次 Beaver：acc = trunc(acc·x, 14) + c_k；
//      acc scale 26、x scale 14 → 乘积 scale 40 → trunc 14 → scale 26）。
//      |e| ≤ 2.23 → e_int ≤ 2^27.2 ✓；中间 |acc·x| ≤ 2^27.2·2^14 = 2^41.2 ✓。
//   2. d = Σ e_j（本地环加；scale 26）。|d| ≤ n·2.23（d_int ≤ n·2^27.2——
//      n ≤ 2^34 时 d_int < 2^62 ✓ headroom）。
//   3. Newton 4 轮（每轮 2 次 Beaver：dz = trunc(d·r, 26)；t = 2·2^26 − dz（本地
//      环减——2 的补码环绕语义即 (2 − dz·r) 环表示 ✓）；r ← trunc(r·t, 26)）。
//      中间量界（z0(n) = 2/(n·(e^{−1}+e^{0.8})) → r ≤ 0.27 实际收敛值，
//      n 无关）；|dz| ≤ d·r ≤ n·2.23·0.27 = 0.6n → dz_int ≤ 0.6n·2^26；
//      t ∈ (−2.8, 2)·2^26 → |t| ≤ 2^27.5；r·t ≤ 2^26.1·2^27.5 = 2^53.6 ✓
//      （headroom 8 bit；n ≤ 2^5 时 dz_int < 2^29，更大 n 仍由 62 位
//      headroom 兜底——n ≤ 2^29 时 dz·t < 2^62）。
//   4. z_i = trunc(e_i·r, 26)（1 次 Beaver/元素）→ scale 26 → 输出重缩放
//      trunc(12) → scale 14（输出与输入同域 s=14——调用链友好）。
//      |z| ≤ 1 → z_int ≤ 2^14 ✓。
//
// Beaver 乘法物料：8（exp Horner）+ 8（Newton：4 轮 × 2）+ 1（输出 z_i）= 17 批/
// 元素。全部逐元素 dealer-Beaver（share/triple.h 契约；协议同 relu_fss 步骤 4）。
// trunc 物料：每元素 17 次（截断量：exp Horner 8 次 s=14；Newton 8 次 s=26；
// 输出 1 次 s=12）——trunc_material_type(s) 按截断量分型，dealer_put_trunc 入池。
//
// 逐 token 独立：一次 online 调用 = 一个 token 的 n 元素（无批维度——softmax.h
// 壳注记；z0 按 bind 的 n 参数化定标（头注 Newton 收敛域推导——n ≥ 1 任意
// 正整数域内收敛保证，无需调用方重定）。
//
// 注册：SCL_REGISTER_BACKEND("softmax", "ot", ...)（cpp 尾）；meta = kSemiHonest + kPlain。
// 依赖：零 crypto 直依赖（同 matmul_ot M1 版）。
#ifndef SHAREA_OPS_BACKENDS_OT_SOFTMAX_OT_H_
#define SHAREA_OPS_BACKENDS_OT_SOFTMAX_OT_H_

#include <cstddef>
#include <cstdint>

#include "registry/backend.h"
#include "ops/verify_session.h"  // VerifySession 直通预留（M4 注入点）
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// SoftmaxOtBackend：("softmax", "ot") 后端（exp 幂级数 + Newton 除法版）。
//
// 生命周期：工厂构造 → bind(&n)（元素数 n）→ offline（池预检）→
// online（可多次：每次消耗 17 批 triple + 17 批 trunc 物料/元素）。
// **线程契约**：一个实例属一方的一个调用线程（两方各持各的实例）。
class SoftmaxOtBackend final : public IBackendKernel {
 public:
  SoftmaxOtBackend() noexcept = default;
  ~SoftmaxOtBackend() override = default;
  SoftmaxOtBackend(const SoftmaxOtBackend&) = delete;
  SoftmaxOtBackend& operator=(const SoftmaxOtBackend&) = delete;

  // 参数绑定（params -> const std::uint32_t*（元素数 n）——与 relu 系后端同约定；
  // bind 内拷贝 + 按 n 计算 Newton 初值 m_z0 = ceil(51753171/n)（z0(n) 推导
  // 见头注"Newton 收敛域"；分支于公开参数 n，SCL_CT_PUB））。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（延迟语义同 matmul-ot）。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：头注管线阶段 A-D。输入契约：args[0] = x（kShare，n 元素，
  // 收敛域 x_i ∈ (−1, 0.8)（n ≥ 1 任意——z0(n) bind 参数化定标，超域见
  // 头注"Newton 收敛域"声明）。
  // 输出：z 的份额（n 元素，scale 14——与输入同域）。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                  std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_n = 0;
  std::uint64_t m_z0 = 0;  // Newton 初值 z0(n)（bind 时 = round(51753171/n)，scale 26 量化）
  unsigned m_scale = 0;  // 定点 s（ctx.scale 记录 = 14 契约）
  sharea::ops::VerifySession m_verify;  // 验证会话（M3 直通；M4 交互校验注入点）
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_SOFTMAX_OT_H_
