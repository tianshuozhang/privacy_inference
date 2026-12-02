// ops/transformer/softmax.cpp —— SecureSoftmax 用户 API 壳实现（development-plan.md §6.4-1）
#include "ops/transformer/softmax.h"

#include <utility>

namespace sharea::ops {

SecureSoftmax::SecureSoftmax(std::uint32_t n, const char* backend_name) noexcept : m_n(n) {
  const BackendMeta* meta = sharea::lookup("softmax", backend_name);
  if (meta == nullptr) {
    return;
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return;
  }
  IBackendKernel* kernel = mk.value();
  m_kernel.reset(kernel);
  // bind 的 params 载荷 = 裸 uint32 指针（n；与 relu 壳/后端约定一致）。
  std::uint32_t params = n;
  Status s = kernel->bind(&params);
  if (s.is_err()) {
    m_kernel.reset();
    return;
  }
  m_meta = meta;
}

Status SecureSoftmax::offline(PartyCtx& ctx) {
  if (m_kernel == nullptr) {
    return Status::err({SclErrorCode::kUnsupported, "SecureSoftmax: backend not bound"});
  }
  return m_kernel->offline(ctx, ctx.pool());
}

Result<std::vector<Share>> SecureSoftmax::online(PartyCtx& ctx, std::vector<InputArg> args) {
  if (m_kernel == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "SecureSoftmax: backend not bound"});
  }
  if (args.size() != 1) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureSoftmax: expects 1 input (x)"});
  }
  if (args[0].kind != InputKind::kShare || args[0].share.size() != m_n) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureSoftmax: input must be kShare of n elements"});
  }
  return m_kernel->online(ctx, args.data(), args.size());
}

}  // namespace sharea::ops
