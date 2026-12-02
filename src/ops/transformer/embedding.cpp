// ops/transformer/embedding.cpp —— SecureEmbedding 用户 API 壳实现
// （development-plan.md §6.4-1；对齐 ops/relu/relu.cpp 的壳结构）
#include "ops/transformer/embedding.h"

#include <utility>

namespace sharea::ops {

SecureEmbedding::SecureEmbedding(std::uint32_t rows, std::uint32_t cols,
                                 const char* backend_name) noexcept
    : m_rows(rows), m_cols(cols) {
  const BackendMeta* meta = sharea::lookup("embedding", backend_name);
  if (meta == nullptr) {
    return;
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return;
  }
  IBackendKernel* kernel = mk.value();
  m_kernel.reset(kernel);
  EmbeddingParams params{rows, cols};
  Status s = kernel->bind(&params);
  if (s.is_err()) {
    m_kernel.reset();
    return;
  }
  m_meta = meta;
}

Status SecureEmbedding::offline(PartyCtx& ctx) {
  if (m_kernel == nullptr) {
    return Status::err({SclErrorCode::kUnsupported, "SecureEmbedding: backend not bound"});
  }
  return m_kernel->offline(ctx, ctx.pool());
}

Result<std::vector<Share>> SecureEmbedding::online(PartyCtx& ctx,
                                                   std::vector<InputArg> args) {
  if (m_kernel == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "SecureEmbedding: backend not bound"});
  }
  if (args.size() != 2) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureEmbedding: expects 2 inputs (x, T)"});
  }
  // x：client 侧 kLocalPlain 单标量（server 侧 kShare 1 元素占位）。
  const std::size_t x_elems = 1;
  // T：server 侧 kLocalPlain rows*cols（client 侧 kShare rows*cols 占位）。
  const std::size_t table_elems =
      static_cast<std::size_t>(m_rows) * static_cast<std::size_t>(m_cols);
  // 各输入按角色合法形态二选一（长度对齐角色形态；角色错配由后端显式拒绝
  // ——壳只做长度/形态的表校验）。
  const bool x_ok = (args[0].kind == InputKind::kLocalPlain && args[0].plain_len == x_elems) ||
                    (args[0].kind == InputKind::kShare && args[0].share.size() == x_elems);
  const bool t_ok = (args[1].kind == InputKind::kLocalPlain && args[1].plain_len == table_elems) ||
                    (args[1].kind == InputKind::kShare && args[1].share.size() == table_elems);
  if (!x_ok || !t_ok) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch,
         "SecureEmbedding: x must be scalar (kLocalPlain client / kShare) and T must be rows*cols (kLocalPlain server / kShare)"});
  }
  return m_kernel->online(ctx, args.data(), args.size());
}

}  // namespace sharea::ops
