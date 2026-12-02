// ops/transformer/gelu.h —— SecureGELU 用户 API 壳（development-plan.md §2.2 Transformer 算子、
// §6.4-1；coding-standard.md §4.7 offline/online 对称）
//
// 职责宪章（§5.2）：同 relu 壳（shape 校验、输入分发、后端调用；零 crypto——
// 本壳不 include crypto 任何头，check-deps 规则 1 家族）。
//
// 用户视角：
//   SecureGELU gelu(n, "ot");
//   gelu.offline(ctx);
//   auto y = gelu.online(ctx, {InputArg(x_share)});   // n 元素 GELU(x)
//
// 输入契约（M3 ot 后端）：args[0] = x 份额（kShare，n 元素，定点 s 编码；
// 后端声明输入域 |x| < 6——超域多项式近似失效，头注见 gelu_ot.h）。
// 输出：y = GELU(x) 的本方份额（n 元素；同域定点值）。
//
// M3 ot 后端语义（分段结构涌现的多项式路线，协议见 ops/backends/ot/gelu_ot.h 注记）：
//   G(x) = 0.5·(x + E(x))，E 偶函数以 x² 的 Chebyshev 级数逼近——
//   恒等段（x≥2 ⇒ E(x)≈x）与零段（x≤−2 ⇒ E(x)≈−x）以饱和形式涌现，无需比较原语。
#ifndef SHAREA_OPS_TRANSFORMER_GELU_H_
#define SHAREA_OPS_TRANSFORMER_GELU_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// SecureGELU：GELU 算子的用户 API 壳（构造/生命周期语义同 SecureReLU）。
class SecureGELU {
 public:
  // n：元素数（一维向量语义，逐 token 独立元素）。
  SecureGELU(std::uint32_t n, const char* backend_name) noexcept;

  ~SecureGELU() = default;
  SecureGELU(const SecureGELU&) = delete;
  SecureGELU& operator=(const SecureGELU&) = delete;
  SecureGELU(SecureGELU&&) noexcept = default;
  SecureGELU& operator=(SecureGELU&&) noexcept = default;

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

#endif  // SHAREA_OPS_TRANSFORMER_GELU_H_
