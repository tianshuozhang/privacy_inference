// ops/transformer/ln_fused.cpp —— SecureLayerNormFused 用户 API 壳实现
// （M3-6.4-3 算子融合 BLB 路线；对齐 ops/transformer/layernorm.cpp 的壳结构）
#include "ops/transformer/ln_fused.h"

#include <utility>

namespace sharea::ops {

SecureLayerNormFused::SecureLayerNormFused(LnFusedParams shape,
                                             const char* backend_name) noexcept
    : m_shape(shape) {
  const BackendMeta* meta = sharea::lookup("lnfused", backend_name);
  if (meta == nullptr) {
    return;
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return;
  }
  IBackendKernel* kernel = mk.value();
  m_kernel.reset(kernel);
  LnFusedParams params{shape.M, shape.K, shape.N, shape.prescale_bits};
  Status s = kernel->bind(&params);
  if (s.is_err()) {
    m_kernel.reset();
    return;
  }
  m_meta = meta;
}

Status SecureLayerNormFused::offline(PartyCtx& ctx) {
  if (m_kernel == nullptr) {
    return Status::err({SclErrorCode::kUnsupported, "SecureLayerNormFused: backend not bound"});
  }
  return m_kernel->offline(ctx, ctx.pool());
}

Result<std::vector<Share>> SecureLayerNormFused::online(PartyCtx& ctx,
                                                       std::vector<InputArg> args) {
  if (m_kernel == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "SecureLayerNormFused: backend not bound"});
  }
  if (args.size() != 4) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument,
         "SecureLayerNormFused: expects 4 inputs (x, W, gamma, beta)"});
  }
  const std::size_t mk = static_cast<std::size_t>(m_shape.M) * m_shape.K;
  const std::size_t kn = static_cast<std::size_t>(m_shape.K) * m_shape.N;
  const std::size_t n = m_shape.N;
  if (args[0].kind != InputKind::kShare || args[0].share.size() != mk) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureLayerNormFused: x must be kShare of M*K elements"});
  }
  // W：kShare（K*N）或 kLocalPlain（K*N——角色形态细节由后端校验）。
  const bool w_ok = (args[1].kind == InputKind::kShare && args[1].share.size() == kn) ||
                   (args[1].kind == InputKind::kLocalPlain && args[1].plain_len == kn);
  if (!w_ok) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureLayerNormFused: W must be kShare or kLocalPlain of K*N elements"});
  }
  // γ/β：kShare（N 元素）或 kLocalPlain（N 元素）。
  for (std::size_t k = 2; k < 4; ++k) {
    const bool ok_len =
        (args[k].kind == InputKind::kShare) ? (args[k].share.size() == n)
                                            : (args[k].kind == InputKind::kLocalPlain &&
                                               args[k].plain_len == n);
    if (!ok_len) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kShapeMismatch,
           "SecureLayerNormFused: gamma/beta must be kShare or kLocalPlain of N elements"});
    }
  }
  return m_kernel->online(ctx, args.data(), args.size());
}

}  // namespace sharea::ops
