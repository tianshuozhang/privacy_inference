// ops/poly/poly.cpp —— SecurePolyMul2 用户 API 壳实现（development-plan.md §6.4-2）
#include "ops/poly/poly.h"

#include <utility>

#include "registry/backend.h"

namespace sharea::ops {

namespace {

// PolyMul2 绑定参数（bind 的类型擦除 params 载荷；实现侧 down cast——
// 与 ReluParams 同模式：壳内定义、后端拷贝（单 uint32_t 元素数））。
struct PolyMul2Params {
  std::uint32_t n;
};

}  // namespace

SecurePolyMul2::SecurePolyMul2(std::uint32_t n, const char* backend_name) noexcept
    : m_n(n) {
  const BackendMeta* meta = sharea::lookup("mul2", backend_name);
  if (meta == nullptr) {
    return;  // 未绑定态（offline 首报）
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return;
  }
  IBackendKernel* kernel = mk.value();
  m_kernel.reset(kernel);
  PolyMul2Params params{n};
  Status s = kernel->bind(&params);
  if (s.is_err()) {
    m_kernel.reset();
    return;
  }
  m_meta = meta;
}

Status SecurePolyMul2::offline(PartyCtx& ctx) {
  if (m_kernel == nullptr) {
    return Status::err({SclErrorCode::kUnsupported, "SecurePolyMul2: backend not bound"});
  }
  return m_kernel->offline(ctx, ctx.pool());
}

Result<std::vector<Share>> SecurePolyMul2::online(PartyCtx& ctx,
                                                 std::vector<InputArg> args) {
  if (m_kernel == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "SecurePolyMul2: backend not bound"});
  }
  // shape 校验（§7.4 外壳校验）：x/y/w 均 n 元素（长度是公开元数据，§4.8）。
  if (args.size() != 3) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecurePolyMul2: expects 3 inputs (x, y, w)"});
  }
  for (std::size_t i = 0; i < 3; ++i) {
    if (args[i].kind != InputKind::kShare || args[i].share.size() != m_n) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kShapeMismatch, "SecurePolyMul2: inputs must be kShare of n elements"});
    }
  }
  return m_kernel->online(ctx, args.data(), args.size());
}

}  // namespace sharea::ops
