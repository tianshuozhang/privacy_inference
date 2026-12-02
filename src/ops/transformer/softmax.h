// ops/transformer/softmax.h —— SecureSoftmax 用户 API 壳（development-plan.md §2.2 Transformer
// 算子、§6.4-1；coding-standard.md §4.7 offline/online 对称）
//
// 职责宪章（§5.2）：同 gelu 壳（shape 校验、输入分发、后端调用；零 crypto）。
//
// 用户视角：
//   SecureSoftmax sm(n, "ot");
//   sm.offline(ctx);
//   auto z = sm.online(ctx, {InputArg(x_share)});   // 逐 token 独立 softmax
//
// 语义：**逐 token 独立 softmax（行内 n 个元素归一化，无 batch 维）**：
//   z_i = exp(x_i) / Σ_{j<n} exp(x_j)   （i = 0..n−1）
// M1 无批维度（同 relu 壳注记）；M3 ot 后端协议见 ops/backends/ot/softmax_ot.h。
//
// 输入契约（M3 ot 后端，**测试受限域，头注如实声明**）：
//   args[0] = x 份额（kShare，n 元素，定点 s 编码）；后端声明的 Newton 收敛域：
//   x_i ∈ (−1, 0.8)（n 元素全在该域内；softmax_ot.h 头注推导）。超域 Newton 除法
//   可能发散（错误结果而非错误码——域检查是调用方/量化工具职责，见该后端头注）。
// 输出：z 的本方份额（n 元素；Σ z_i ≈ 1）。
#ifndef SHAREA_OPS_TRANSFORMER_SOFTMAX_H_
#define SHAREA_OPS_TRANSFORMER_SOFTMAX_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// SecureSoftmax：Softmax 算子的用户 API 壳（构造/生命周期语义同 SecureGELU）。
class SecureSoftmax {
 public:
  // n：token 的元素维（一维向量语义；一 token = 一次 online 调用）。
  SecureSoftmax(std::uint32_t n, const char* backend_name) noexcept;

  ~SecureSoftmax() = default;
  SecureSoftmax(const SecureSoftmax&) = delete;
  SecureSoftmax& operator=(const SecureSoftmax&) = delete;
  SecureSoftmax(SecureSoftmax&&) noexcept = default;
  SecureSoftmax& operator=(SecureSoftmax&&) noexcept = default;

  const BackendMeta* meta() const noexcept { return m_meta; }

  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 输入：args[0] = x（kShare，n 元素）。返回：单元素 vector{z 份额}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                  std::vector<InputArg> args);

 private:
  std::uint32_t m_n = 0;
  const BackendMeta* m_meta = nullptr;
  std::unique_ptr<IBackendKernel> m_kernel;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_TRANSFORMER_SOFTMAX_H_
