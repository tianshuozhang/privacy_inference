// ops/backends/ot/embedding_ot.h —— Embedding-OT 后端（双 Beaver 行选择，
// r 一次性掩码保护 client 行索引；development-plan.md §2.2 Transformer 算子
// "Embedding（OT 查表）"、§6.4-1）
//
// ============ 输入形态 ============
// client 持 x = token id（**明文 uint64 标量**，kLocalPlain 于 client 侧合法
// ——client 输入本来明文持有，测试直接明文对拍；**server 侧 x 为 kLocalPlain
// 是编排错误，显式拒绝**——server 不知 x）；server 持表 T（rows×cols 明文
// kLocalPlain，行主序，定点 s；**client 侧 T 为 kLocalPlain 显式拒绝**——
// client 不持词表）。非持有方传 kShare 零份额占位（加法份额化视角，
// 对齐 matmul_ot 的 W 形态先例）。
//
// ============ 协议定稿（唯一权威表述；证明见本节） ============
// 记 P0 = server（持 T）、P1 = client（持 x）。
// 物料 λ = one-hot(r)，r ∈ [0, rows) 一致随机（r-mask 物料；**r 每物料
// 一次性**——跨调用重用会泄漏行选择差分，安全前提）。
// 秘密向量 u' = onehot(x) − λ（份额构造，零信道）：
//   <u'>_0 = 0 − <λ>_0（server 本地）；<u'>_1 = onehot(x) − <λ>_1（client
//   本地——onehot(x) 是 client 自身明文）。Σ<u'> = onehot(x) − λ ✓。
// 协议（2 次 Beaver 顺序执行，各 1 轮 e/f 公开交换；**m = x+r 全程不上
// 信道**）：
//   Beaver₁：a = u'（秘密 1×rows）、b = T（server 明文——份额化视角
//     <T>_0 = T、<T>_1 = 0）→ <u'·T>_i（= T[x] − T[r] 的份额）；
//   Beaver₂：a = λ（秘密 1×rows）、b = T → <λ·T>_i（= T[r] 的份额）；
//   <y>_i = <u'·T>_i + <λ·T>_i（本地环加）。
//
// ============ 正确性证明（份额代数，严格） ============
// Beaver 重整式两份之和（share/triple.h 契约）：Σ<a·b> = a·b。
// 故 Σ<y> = u'·T + λ·T = (onehot(x) − λ)·T + λ·T = onehot(x)·T = T[x] ✓。
// （onehot(x)·T = Σ_j [j==x]·T[j,:] = T[x,:] ——矩阵积定义。）
// 定点语义：无截断（one-hot ∈ {0,1}，T 定点值环积不引入缩放）——输出
// **协议精确**，exact-match 对拍。
//
// ============ 安全性注记（semi-honest，如实声明） ============
// - **m = (x + r) mod rows 不上信道**：优于任务书骨架（"client 发 m"变体）
//   之处——r 的掩码作用内嵌于 u' 的份额构造（onehot(x) 被 λ 偏置、再被
//   Beaver 的 A 矩阵一次一密掩蔽于公开值 e = u' − A 中）；
// - 两次 Beaver 的公开交换值 e₁/e₂ 均被各自一致随机 A 掩蔽（Beaver 标准
//   安全论证）；T 明文绝不上信道（server 本地消费）；
// - r 一次性：λ 跨调用重用则 u' 差分联立可解行选择差——物料每份一次；
// - "ot" 后端名同 matmul_ot 的 M1 先例：dealer triple 物料近似（真正
//   1-out-of-rows OT / Silent OT 物料源替换 M4+ 评估，接口/协议/布局三不变）。
//
// ============ 物料账单（每次 online 消耗） ============
//   "ops.embedding.rmask"（shape = (rows,)）                     × 1
//     data = <λ>_本方（rows）——λ = one-hot(r)；
//   triple_material_type()，triple_matmul_shape(1, rows, cols)   × 2
//     （Beaver₁ 与 Beaver₂ 各一份：A(1×rows)、B(rows×cols)、C = A·B(1×cols)
//     ——share/triple.h 矩阵 triple 契约。）
//   生成器：make_embedding_material_pair + make_triple_matmul ×2
//   （ops/backends/ot/material_gen.h——对齐 relu_fss 的 R 段做法）。
//
// CT 声明（§4.1）：全部分支仅依赖公开元数据（kind/角色/公开参数
// rows/cols）——SCL_CT_PUB 语义；份额循环直线无分支。
//
// 注册：SCL_REGISTER_BACKEND("embedding", "ot", ...)（cpp 尾）；
// meta：SecurityLevel = kSemiHonest、auth_compat = kPlain。
// VerifySession：online 首尾 begin/finish_online 透传（M4 校验注入点）。
#ifndef SHAREA_OPS_BACKENDS_OT_EMBEDDING_OT_H_
#define SHAREA_OPS_BACKENDS_OT_EMBEDDING_OT_H_

#include <cstddef>
#include <cstdint>

#include "ops/verify_session.h"
#include "registry/backend.h"
#include "registry/material.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// Embedding 物料类型注册名（一次性 one-hot 掩码份额物料；
// shape = (rows,)：data = <λ>_本方——语义/正确性推导见上"协议定稿"节）。
inline constexpr const char* kEmbeddingRmaskMaterialName = "ops.embedding.rmask";

// Embedding r-mask 物料类型 id（幂等注册；定义在本后端 .cpp——对齐
// trunc_material_type 的 cpp 定义模式）。
sharea::MaterialTypeId embedding_rmask_material_type();

// Embedding r-mask 物料 shape（rows words；rows 为词表行数）。
inline sharea::Shape embedding_rmask_shape(std::uint32_t rows) noexcept {
  sharea::Shape sh;
  sh.dims[0] = rows;
  sh.ndim = 1;
  return sh;
}

// EmbeddingOtBackend：("embedding", "ot") 后端。
//
// 生命周期：工厂构造 → bind(&EmbeddingParams) → offline（池预检 + scale
// 记录）→ online（可多次：每次消耗头注物料账单一份——r/λ 每次新物料，
// 一次性）。
// 线程契约：一个实例属一方的一个调用线程。
class EmbeddingOtBackend final : public IBackendKernel {
 public:
  EmbeddingOtBackend() noexcept = default;
  ~EmbeddingOtBackend() override = default;
  EmbeddingOtBackend(const EmbeddingOtBackend&) = delete;
  EmbeddingOtBackend& operator=(const EmbeddingOtBackend&) = delete;

  // 参数绑定（params -> const EmbeddingParams*；bind 内拷贝；rows ≥ 1、
  // cols ≥ 1）。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（延迟语义同 matmul-ot）+ 记录 ctx.scale()（协议无缩放
  // 语义，s 仅作 T/x 编码约定透传）。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：输入契约：args[0] = x（client 侧 kLocalPlain 1 元素 / server 侧
  // kShare 1 元素零份额占位）；args[1] = T（server 侧 kLocalPlain rows*cols /
  // client 侧 kShare 占位）。返回：单元素 vector{y = T[x] 的本方份额
  // （cols 元素，scale s，协议精确）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                  std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_rows = 0;
  std::uint32_t m_cols = 0;
  unsigned m_scale = 0;  // 定点 s（offline 记录；透传）
  VerifySession m_verify;
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_EMBEDDING_OT_H_
