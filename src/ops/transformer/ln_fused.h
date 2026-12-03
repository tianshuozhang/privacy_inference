// ops/transformer/ln_fused.h —— SecureLayerNormFused 用户 API 壳（M3-6.4-3
// 算子融合 BLB 路线：matmul → LayerNorm 融合；development-plan.md §2.2
// Attention/融合 BLB 路线、§5.1/§5.5；coding-standard.md §4.7 offline/online 对称）
//
// 职责宪章（§5.2）：同 layernorm 壳（shape 校验、输入分发、后端调用；零 crypto
// ——本壳不 include crypto 任何头）。
//
// 用户视角：
//   SecureLayerNormFused lnf({M, K, N}, "ot");
//   lnf.offline(ctx);
//   auto y = lnf.online(ctx, {InputArg(x_share),          // x：M×K 份额
//                             InputArg(W, kLocalPlain),    // W：server 明文 K×N
//                             InputArg(gamma, kLocalPlain), // γ：server 明文 N
//                             InputArg(beta, kLocalPlain)}); // β：server 明文 N
//
// 语义：y = LayerNorm(x·W)（M 行独立 LN，特征维 N；定点 s = ctx.scale()）：
//   每行 i：Y_i = x_i·W（1×K · K×N）→ μ_i、v̂_i、var_i、σ_i →
//   y_i = v̂_i/σ_i·γ + β。
// 融合语义（BLB：LayerNorm 前的线性层输出不单独成 kernel/不类型擦除往返——
// matmul 的 Beaver 原始输出份额（raw scale 2s）在**同一后端内部**直接接
// LayerNorm 的统计计算，省掉的环节与通信量对比口径见
// ops/backends/ot/ln_fused_ot.h 头注"融合语义声明"节）。
//
// 输入契约（M3 ot 后端）：
//   args[0] = x：kShare（双方各 M·K 元素，定点 s）；
//   args[1] = W：kShare（K·N 双方份额）或 kLocalPlain（server 明文 K·N
//               ——client 侧显式拒绝，对齐 matmul_ot 的 W 形态）；
//   args[2] = γ：kShare（N 元素）或 kLocalPlain（server 明文 N 元素）；
//   args[3] = β：同 γ。
// 输出：单元素 vector{y 的本方份额（M·N 元素，行主序，定点 s）}。
// σ 的 Goldschmidt 迭代为近似算法——输出带容差对拍（精度带声明见后端头注）。
//
// prescale_bits（LnFusedParams 字段）：Goldschmidt 精度带预缩放位数（公开
// 参数，默认 0 = 不缩放）——行 var(U) 超精度带 [0.02, 2.9] 时按 k 位截断
// 预缩放（α = 2^-k）落带，输出实数值不变（后端 ln_fused_ot.h 头注精度域
// 声明）。
#ifndef SHAREA_OPS_TRANSFORMER_LN_FUSED_H_
#define SHAREA_OPS_TRANSFORMER_LN_FUSED_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// LnFusedParams：bind 的类型擦除参数（壳定义、后端拷贝——LayerNormParams/
// MatMulShape 同模式；放壳公开头供后端 TU down cast）。
struct LnFusedParams {
  std::uint32_t M = 0;  // 行数（token 数）
  std::uint32_t K = 0;  // 输入特征维（matmul 内维）
  std::uint32_t N = 0;  // 输出特征维（LayerNorm 特征维）
  // Goldschmidt 精度带预缩放位数 k（公开参数——**作用于 matmul 段之后的
  // U 行份额**（每行截 k 位 = 预缩放 α = 2^-k），行 var 按 4^-k 落回精度带
  // [0.02, 2.9]；LN 对输入缩放不变 ⇒ 输出实数值不变。默认 0 = 不缩放。
  // 调用方按明文 W 分布离线估计行 var 档位选 k（server 侧 W 为 LocalPlain
  // 可见——自动档位公式见 bert_base.cc 头注）。k ∈ [0, 12]。
  std::uint32_t prescale_bits = 0;
};

// SecureLayerNormFused：融合 matmul→LayerNorm 算子的用户 API 壳（生命周期
// 语义同 SecureMatMul/SecureLayerNorm：构造绑定后端，未绑定态延迟报错；
// online 可重复调用，每次消耗一份离线物料组）。
class SecureLayerNormFused {
 public:
  // shape：{M, K, N}（y[M,N] = LayerNorm(x[M,K]·W[K,N]) 行主序）。
  SecureLayerNormFused(LnFusedParams shape, const char* backend_name) noexcept;

  ~SecureLayerNormFused() = default;
  SecureLayerNormFused(const SecureLayerNormFused&) = delete;
  SecureLayerNormFused& operator=(const SecureLayerNormFused&) = delete;
  SecureLayerNormFused(SecureLayerNormFused&&) noexcept = default;
  SecureLayerNormFused& operator=(SecureLayerNormFused&&) noexcept = default;

  const BackendMeta* meta() const noexcept { return m_meta; }

  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 输入契约见文件头（4 输入）。返回：单元素 vector{y 份额（M·N 元素）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                 std::vector<InputArg> args);

 private:
  LnFusedParams m_shape;
  const BackendMeta* m_meta = nullptr;
  std::unique_ptr<IBackendKernel> m_kernel;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_TRANSFORMER_LN_FUSED_H_
