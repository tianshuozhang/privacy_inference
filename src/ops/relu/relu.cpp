// ops/relu/relu.cpp —— SecureReLU 用户 API 壳实现（development-plan.md §6.1-7）
#include "ops/relu/relu.h"

#include <utility>

namespace sharea::ops {

namespace {

// ReLU 绑定参数（bind 的类型擦除 params 载荷；实现侧 down cast——
// 与 MatMulShape 同模式：壳定义、后端拷贝）。
struct ReluParams {
  std::uint32_t n;
};

}  // namespace

SecureReLU::SecureReLU(std::uint32_t n, const char* backend_name) noexcept : m_n(n) {
  const BackendMeta* meta = sharea::lookup("relu", backend_name);
  if (meta == nullptr) {
    return;
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return;
  }
  IBackendKernel* kernel = mk.value();
  m_kernel.reset(kernel);
  ReluParams params{n};
  Status s = kernel->bind(&params);
  if (s.is_err()) {
    m_kernel.reset();
    return;
  }
  m_meta = meta;
}

Status SecureReLU::offline(PartyCtx& ctx) {
  if (m_kernel == nullptr) {
    return Status::err({SclErrorCode::kUnsupported, "SecureReLU: backend not bound"});
  }
  return m_kernel->offline(ctx, ctx.pool());
}

Result<std::vector<Share>> SecureReLU::online(PartyCtx& ctx, std::vector<InputArg> args) {
  if (m_kernel == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "SecureReLU: backend not bound"});
  }
  if (args.size() != 1) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureReLU: expects 1 input (x)"});
  }
  if (args[0].kind != InputKind::kShare || args[0].share.size() != m_n) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureReLU: input must be kShare of n elements"});
  }
  return m_kernel->online(ctx, args.data(), args.size());
}

}  // namespace sharea::ops
