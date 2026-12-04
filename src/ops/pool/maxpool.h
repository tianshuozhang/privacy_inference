// ops/pool/maxpool.h —— SecureMaxPool 用户 API 壳（一等 kernel 化：
// M2 债务"MaxPool 用 AvgPool 替代"的划销；development-plan.md §2.2 非线性层
// "比较协议"路线、pool.h 头注的 M2 占位）
//
// ============ 组合路线决策（§5.1-5 横向禁令的兑现，头注强制声明）============
// maxpool 无新协议逻辑：核心恒等式（份额代数，精确——无截断无 scale 变更）：
//   max(a, b) = b + ReLU(a − b)
//   （a ≥ b 时 ReLU(a−b) = a−b → b+a−b = a ✓；a < b 时 ReLU(a−b) = 0
//    → b ✓；ReLU(x) = x·[x≥0] 即 relu_fss 的 DReLU 语义——DCF 比较指示
//    d ∈ {0,1} 无量纲，乘积保持 x 的定点域，输出与输入同 scale（relu_fss
//    头注步骤 5 同推导））。
// 本壳经注册表 lookup("relu", backend) 取子 kernel 实例编排（conv→matmul
// / attention→matmul+softmax 的组合壳同一路线），**不注册 ("maxpool", b)
// 新后端、不 include ops/relu/relu.h**（§5.1-5；比较原语的全部密码学在
// relu-fss 既有后端内）。
//
// ============ 窗口归约（锦标赛——任务书路线：两两比较链）============
// k = k_h·k_w 个窗口元素 → k−1 次 max 比较（ pairwise 归约树：
// 2×2 窗口 = max(a,b) → max(c,d) → 两胜者决赛 = 3 比较，6 两两的一半）。
// 归约逐轮批量：第 r 轮全部窗口的全部配对一次 relu online 批量调用
// （n = W·pairs_r，W = C·out_h·out_w 窗口数——窗口间独立，无协议串行）；
// 奇元素轮空直传。轮数 = ceil(log2(k))。
//
// 输入/输出契约：
//   args[0] = x：kShare（C·H·W 元素，行主序 [c][h][w]，定点 s = ctx.scale()
//              ——任意 s（ReLU 指示位无量纲，链上无 scale 约束）；
//              |x_signed| < 2^62 headroom（relu_fss 域——quantize 工具口径））；
//   返回：单元素 vector{y 份额（C·out_h·out_w，行主序 [c][oh][ow]，
//          **与输入同 scale**）}。
// 精度语义：**协议精确**（份额代数恒等式 + DCF 指示精确 + Beaver 精确——
// 无截断、无近似），明文对拍 exact-match（定点整数域）。
//
// ============ 物料账单（实际 acquire 口径，每次 online）============
// relu-fss 关联物料（make_relu_material_pair 布局，R/r/A/B/C/DCF keys）：
//   逐轮累计 Σ_r pairs_r · W 份 = (k−1)·W 份
//   （每比较一次 = 一份 n=1 语义的关联物料；批量调用按轮聚合——relu_fss
//   一次 online(n) 消耗一份 shape(n) 的 relu 物料，轮内 pairs 数即 n）。
//
// 用户视角（接口对齐 SecureAvgPool/pool.h）：
//   SecureMaxPool pool(MaxPoolParams{...});
//   pool.offline(ctx);
//   auto y = pool.online(ctx, {InputArg(x_share)});
#ifndef SHAREA_OPS_POOL_MAXPOOL_H_
#define SHAREA_OPS_POOL_MAXPOOL_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// MaxPoolParams：对齐 PoolParams（pool.h）的形状参数（标准不重叠池化：
// 窗口恰分——非整除拒绝，调用方保证；同 AvgPool 的 valid 语义口径）。
struct MaxPoolParams {
  std::uint32_t channels = 0;  // C
  std::uint32_t in_h = 0;
  std::uint32_t in_w = 0;
  std::uint32_t k_h = 0;  // 窗口高
  std::uint32_t k_w = 0;  // 窗口宽
};

// SecureMaxPool：最大池化一等 kernel 壳（max = b + ReLU(a−b) 的锦标赛归约
// ——组合壳，无自有后端；生命周期语义同 SecureAvgPool：构造校验/延迟报错，
// online 可重复调用，每次消耗一份头注物料账单）。
class SecureMaxPool {
 public:
  SecureMaxPool(MaxPoolParams params, const char* backend_name) noexcept;

  ~SecureMaxPool() = default;
  SecureMaxPool(const SecureMaxPool&) = delete;
  SecureMaxPool& operator=(const SecureMaxPool&) = delete;
  SecureMaxPool(SecureMaxPool&&) noexcept = default;
  SecureMaxPool& operator=(SecureMaxPool&&) noexcept = default;

  bool valid() const noexcept { return m_valid; }
  std::uint32_t out_h() const noexcept { return m_valid ? m_out_h : 0; }
  std::uint32_t out_w() const noexcept { return m_valid ? m_out_w : 0; }

  // 离线阶段：逐轮子 kernel 的池预检（延迟语义同 matmul-ot）。
  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 在线阶段：窗口归约锦标赛（头注协议）。输入：args[0] = x（kShare，
  // C·H·W）。返回：单元素 vector{y 份额（C·out_h·out_w，与输入同 scale）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                  std::vector<InputArg> args);

 private:
  MaxPoolParams m_params;
  std::uint32_t m_out_h = 0;
  std::uint32_t m_out_w = 0;
  std::uint32_t m_k = 0;  // k_h·k_w
  bool m_valid = false;
  // 逐轮 relu 子 kernel（bind 到该轮批量 n = W·pairs_r；k=1 退化时空）。
  std::vector<std::unique_ptr<IBackendKernel>> m_rounds;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_POOL_MAXPOOL_H_
