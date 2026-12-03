// ops/transformer/layernorm.cpp —— SecureLayerNorm 用户 API 壳实现
// （development-plan.md §6.4-1；对齐 ops/relu/relu.cpp 的壳结构）
#include "ops/transformer/layernorm.h"

#include <utility>

namespace sharea::ops {

SecureLayerNorm::SecureLayerNorm(std::uint32_t n, const char* backend_name,
                                 std::uint32_t prescale_bits) noexcept
    : m_n(n) {
  const BackendMeta* meta = sharea::lookup("layernorm", backend_name);
  if (meta == nullptr) {
    return;
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return;
  }
  IBackendKernel* kernel = mk.value();
  m_kernel.reset(kernel);
  LayerNormParams params{n, prescale_bits};
  Status s = kernel->bind(&params);
  if (s.is_err()) {
    m_kernel.reset();
    return;
  }
  m_meta = meta;
}

Status SecureLayerNorm::offline(PartyCtx& ctx) {
  if (m_kernel == nullptr) {
    return Status::err({SclErrorCode::kUnsupported, "SecureLayerNorm: backend not bound"});
  }
  return m_kernel->offline(ctx, ctx.pool());
}

Result<std::vector<Share>> SecureLayerNorm::online(PartyCtx& ctx,
                                                   std::vector<InputArg> args) {
  if (m_kernel == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "SecureLayerNorm: backend not bound"});
  }
  if (args.size() != 3) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureLayerNorm: expects 3 inputs (x, gamma, beta)"});
  }
  if (args[0].kind != InputKind::kShare || args[0].share.size() != m_n) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureLayerNorm: input must be kShare of n elements"});
  }
  // γ/β：kShare（n 元素）或 kLocalPlain（n 元素，server 侧——形态细节由后端
  // 校验（client 侧 LocalPlain 拒绝在协议层，对齐 matmul_ot W 处理））。
  for (std::size_t k = 1; k < 3; ++k) {
    const bool ok_len =
        (args[k].kind == InputKind::kShare) ? (args[k].share.size() == m_n)
                                            : (args[k].kind == InputKind::kLocalPlain &&
                                               args[k].plain_len == m_n);
    if (!ok_len) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kShapeMismatch, "SecureLayerNorm: gamma/beta must be kShare or kLocalPlain of n elements"});
    }
  }
  return m_kernel->online(ctx, args.data(), args.size());
}

}  // namespace sharea::ops
