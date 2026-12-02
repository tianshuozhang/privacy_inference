// ops/relu/relu.h —— SecureReLU 用户 API 壳（development-plan.md §5.5、§6.1-7；
// coding-standard.md §4.7 offline/online 对称）
//
// 职责宪章（§5.2）：同 matmul 壳（shape 校验、输入分发、后端调用；零 crypto）。
//
// 用户视角：
//   SecureReLU relu(n, "fss");
//   relu.offline(ctx);
//   auto y = relu.online(ctx, {InputArg(x_share)});   // n 元素 DReLU·x
//
// 输入契约（M1 fss 后端）：args[0] = x 份额（kShare，n 元素，定点 s 编码、
// |x_signed| < 2^62 headroom 域——quantize 工具入口强制）。
// 输出：y = ReLU(x) 的本方份额（n 元素；同域定点值）。
//
// M1 fss 后端语义（Pika 路线的 DCF 组合，ops/backends/fss/relu_fss.h 注记）：
//   y = x·[x ≥ 0]（定点域）——DReLU 指示与 x 的乘积，1 轮在线。
#ifndef SHAREA_OPS_RELU_RELU_H_
#define SHAREA_OPS_RELU_RELU_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// SecureReLU：ReLU 算子的用户 API 壳（构造/生命周期语义同 SecureMatMul）。
class SecureReLU {
 public:
  // n：元素数（一维向量语义；M1 无批维度——Conv im2col 后展平走 matmul）。
  SecureReLU(std::uint32_t n, const char* backend_name) noexcept;

  ~SecureReLU() = default;
  SecureReLU(const SecureReLU&) = delete;
  SecureReLU& operator=(const SecureReLU&) = delete;
  SecureReLU(SecureReLU&&) noexcept = default;
  SecureReLU& operator=(SecureReLU&&) noexcept = default;

  const BackendMeta* meta() const noexcept { return m_meta; }

  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 输入：args[0] = x（kShare，n 元素）。返回：单元素 vector{y 份额}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                   std::vector<InputArg> args);

 private:
  std::uint32_t m_n = 0;
  const BackendMeta* m_meta = nullptr;
  std::unique_ptr<IBackendKernel> m_kernel;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_RELU_RELU_H_
