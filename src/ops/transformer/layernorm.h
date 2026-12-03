// ops/transformer/layernorm.h —— SecureLayerNorm 用户 API 壳（development-plan.md
// §2.2 Transformer 算子、§6.4-1；coding-standard.md §4.7 offline/online 对称）
//
// 职责宪章（§5.2）：同 relu/matmul 壳（shape 校验、输入分发、后端调用；零 crypto）。
//
// 用户视角：
//   SecureLayerNorm ln(n, "ot");
//   ln.offline(ctx);
//   auto y = ln.online(ctx, {InputArg(x_share),         // x：n 元素份额
//                            InputArg(gamma, kLocalPlain),  // γ：server 明文
//                            InputArg(beta, kLocalPlain)});  // β：server 明文
//
// 语义：y = LayerNorm(x)（单向量，n = 特征维；批维度由调用方逐向量驱动——
// M3 无批参数，对齐 relu 的 n 元素向量语义）：
//   μ = Σx_i / n；v̂ = x − μ；var = Σv̂²_i / n；σ = √var；y = v̂/σ·γ + β
// （定点 s 编码，s = ctx.scale()，默认 14；协议细节/精度域声明见
// ops/backends/ot/layernorm_ot.h 头注）。
//
// 输入契约（M3 ot 后端）：
//   args[0] = x：kShare（n 元素，定点 s；测试域：x 值 O(1)——var(x) 落
//              Goldschmidt 设计带，见后端头注精度域声明）；
//   args[1] = γ：kLocalPlain（server 明文 n 元素；client 侧显式拒绝——对齐
//              matmul_ot 的 W 形态）或 kShare（双方份额）；
//   args[2] = β：同 γ。
// 输出：y 的本方份额（n 元素，定点 s）。**注意**：σ 的 Goldschmidt 迭代为
// 近似算法——输出带容差对拍（非 exact-match；容差量级见后端头注）。
#ifndef SHAREA_OPS_TRANSFORMER_LAYERNORM_H_
#define SHAREA_OPS_TRANSFORMER_LAYERNORM_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// LayerNormParams：bind 的类型擦除参数（壳定义、后端拷贝——ReluParams/
// MatMulShape 同模式；放壳公开头供后端 TU down cast）。
struct LayerNormParams {
  std::uint32_t n = 0;  // 特征维（单向量元素数）
  // Goldschmidt 精度带预缩放位数 k（公开参数——x 份额进协议前先截 k 位等价
  // 预缩放 α = 2^-k，var 按 4^-k 落回精度带 [0.02, 2.9]；LN 对输入缩放不变
  // ⇒ 输出实数值不变。默认 0 = 不缩放（var 已落带）。调用方按明文权重分布
  // 离线估计 var 档位选 k（如 server 侧 W 为 LocalPlain 可见——自动档位公式
  // 见 bert_base.cc 头注）。k ∈ [0, 12]（var 上限 2.9·4^12 > 4.5e7 兜底）。
  std::uint32_t prescale_bits = 0;
};

// SecureLayerNorm：LayerNorm 算子的用户 API 壳（生命周期语义同 SecureMatMul/
// SecureReLU：构造绑定后端，未绑定态延迟报错；online 可重复调用，每次消耗
// 一份离线物料组）。
class SecureLayerNorm {
 public:
  // n：特征维（一维向量语义；批由调用方逐向量驱动）。
  // prescale_bits：Goldsmidt 精度带预缩放位数 k（公开参数，默认 0 = 不缩放
  // ——var 超带 [0.02, 2.9] 时按 k 位截断预缩放落带，输出实数值不变；
  // 后端 layernorm_ot.h 头注精度域声明）。
  SecureLayerNorm(std::uint32_t n, const char* backend_name,
                   std::uint32_t prescale_bits = 0) noexcept;

  ~SecureLayerNorm() = default;
  SecureLayerNorm(const SecureLayerNorm&) = delete;
  SecureLayerNorm& operator=(const SecureLayerNorm&) = delete;
  SecureLayerNorm(SecureLayerNorm&&) noexcept = default;
  SecureLayerNorm& operator=(SecureLayerNorm&&) noexcept = default;

  const BackendMeta* meta() const noexcept { return m_meta; }

  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 输入：args[0] = x（kShare，n 元素）；args[1] = γ、args[2] = β
  // （kShare n 元素 或 kLocalPlain n 元素——server 侧明文）。
  // 返回：单元素 vector{y 份额（n 元素）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                 std::vector<InputArg> args);

 private:
  std::uint32_t m_n = 0;
  const BackendMeta* m_meta = nullptr;
  std::unique_ptr<IBackendKernel> m_kernel;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_TRANSFORMER_LAYERNORM_H_
