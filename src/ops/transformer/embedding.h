// ops/transformer/embedding.h —— SecureEmbedding 用户 API 壳（development-plan.md
// §2.2 Transformer 算子、§6.4-1；coding-standard.md §4.7 offline/online 对称）
//
// 职责宪章（§5.2）：同 layernorm 壳（shape 校验、输入分发、后端调用；零 crypto）。
//
// 用户视角：
//   SecureEmbedding emb(rows, cols, "ot");
//   emb.offline(ctx);
//   // client：x = token id 明文标量（kLocalPlain）+ T 占位零份额（kShare）；
//   // server：x 占位零份额（kShare）+ T = 词表明文（kLocalPlain）。
//   auto y = emb.online(ctx, {InputArg(x, kLocalPlain), InputArg(T, kLocalPlain)});
//
// 语义：y = T[x]（词表 T 为 rows×cols 定点矩阵（行主序，s = ctx.scale()），
// x ∈ [0, rows) 为 token id；输出 y 的双方加法份额，cols 元素，协议精确
// 无截断误差——exact-match 对拍，见后端头注正确性推导）。
//
// 输入契约（M3 ot 后端；角色对偶形态——对齐 matmul_ot 的 W 形态处理：
// server 持权重的 2PC 主轴，此处对偶为 client 持输入）：
//   args[0] = x：**client** 侧 kLocalPlain（1 元素，token id 明文标量——
//              client 输入本来明文持有，测试直接明文对拍）；**server** 侧
//              kShare（1 元素零份额占位——x 明文绝不上信道，server 不读）；
//   args[1] = T：**server** 侧 kLocalPlain（rows*cols 元素定点 s，行主序）；
//              **client** 侧 kShare（rows*cols 元素零份额占位——T 明文仅
//              server 使用、绝不上信道）。
// 角色错配（server 传 x 明文 / client 传 T 明文）由后端显式拒绝（协议层）。
// 协议（one-hot 份额化 + Beaver matmul + r 一次性掩码物料；正确性推导见
// ops/backends/ot/embedding_ot.h 头注）：r 每份物料一次性使用（不可重用）。
//
// 输出：单元素 vector{y = T[x] 的本方份额（cols 元素，定点 s）}。
#ifndef SHAREA_OPS_TRANSFORMER_EMBEDDING_H_
#define SHAREA_OPS_TRANSFORMER_EMBEDDING_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// EmbeddingParams：bind 的类型擦除参数（壳定义、后端拷贝——LayerNormParams
// 同模式）。
struct EmbeddingParams {
  std::uint32_t rows = 0;  // 词表行数
  std::uint32_t cols = 0;  // 每行元素数（嵌入维）
};

// SecureEmbedding：Embedding 算子的用户 API 壳（生命周期语义同上）。
class SecureEmbedding {
 public:
  // rows：词表行数；cols：每行维数。
  SecureEmbedding(std::uint32_t rows, std::uint32_t cols,
                 const char* backend_name) noexcept;

  ~SecureEmbedding() = default;
  SecureEmbedding(const SecureEmbedding&) = delete;
  SecureEmbedding& operator=(const SecureEmbedding&) = delete;
  SecureEmbedding(SecureEmbedding&&) noexcept = default;
  SecureEmbedding& operator=(SecureEmbedding&&) noexcept = default;

  const BackendMeta* meta() const noexcept { return m_meta; }

  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 输入契约见文件头（角色对偶形态）。返回：单元素 vector{y 份额}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                  std::vector<InputArg> args);

 private:
  std::uint32_t m_rows = 0;
  std::uint32_t m_cols = 0;
  const BackendMeta* m_meta = nullptr;
  std::unique_ptr<IBackendKernel> m_kernel;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_TRANSFORMER_EMBEDDING_H_
