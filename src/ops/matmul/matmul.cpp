// ops/matmul/matmul.cpp —— SecureMatMul 用户 API 壳实现（development-plan.md §6.1-7）
#include "ops/matmul/matmul.h"

#include <utility>

#include "registry/backend.h"

namespace sharea::ops {

SecureMatMul::SecureMatMul(MatMulShape shape, const char* backend_name) noexcept
    : m_shape(shape) {
  // 注册表 lookup + 工厂构造 + bind（shape 绑定经 IBackendKernel::bind 的
  // 类型擦除 params 传递——本壳定义 params 类型 MatMulShape，后端实现侧
  // down cast；契约：bind 调用内完成拷贝）。
  const BackendMeta* meta = sharea::lookup("matmul", backend_name);
  if (meta == nullptr) {
    return;  // 未绑定态（offline 首报）
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return;
  }
  IBackendKernel* kernel = mk.value();
  m_kernel.reset(kernel);
  Status s = kernel->bind(&m_shape);
  if (s.is_err()) {
    m_kernel.reset();
    return;
  }
  m_meta = meta;
}

Status SecureMatMul::offline(PartyCtx& ctx) {
  if (m_kernel == nullptr) {
    return Status::err(
        {SclErrorCode::kUnsupported, "SecureMatMul: backend not bound"});
  }
  return m_kernel->offline(ctx, ctx.pool());
}

Result<std::vector<Share>> SecureMatMul::online(PartyCtx& ctx,
                                                std::vector<InputArg> args) {
  if (m_kernel == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "SecureMatMul: backend not bound"});
  }
  // shape 校验（§7.4 外壳校验）：x = M*K、W = K*N（长度是公开元数据，§4.8）。
  if (args.size() != 2) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureMatMul: expects 2 inputs (x, W)"});
  }
  const std::size_t x_len = args[0].kind == InputKind::kShare ? args[0].share.size()
                                                              : args[0].plain_len;
  const std::size_t w_len = args[1].kind == InputKind::kShare ? args[1].share.size()
                                                              : args[1].plain_len;
  if (x_len != m_shape.x_elems() || w_len != m_shape.w_elems()) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureMatMul: input shape mismatch"});
  }
  return m_kernel->online(ctx, args.data(), args.size());
}

}  // namespace sharea::ops
