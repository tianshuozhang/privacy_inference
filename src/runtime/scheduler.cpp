// runtime/scheduler.cpp —— SecurityLevel 过滤 + 挑战派生实现（M4-6.5-7）。
#include "runtime/scheduler.h"

#include "registry/backend.h"

namespace sharea {

// 档序比较（registry 枚举底层值序即档序：SemiHonest < Covert <
// MaliciousAbort < Malicious——§5.3 机制一）。
namespace {
bool level_meets(SecurityLevel declared, SecurityLevel required) {
  return static_cast<std::uint8_t>(declared) >=
         static_cast<std::uint8_t>(required);
}
}  // namespace

Status check_chain_security(const std::vector<const IBackendKernel*>& kernels,
                             SecurityLevel required) {
  for (const IBackendKernel* k : kernels) {
    if (k == nullptr) {
      return Status::err({SclErrorCode::kInvalidArgument,
                           "check_chain_security: null kernel"});
    }
    const BackendMeta m = k->meta();
    if (!level_meets(m.security, required)) {
      // 消息只含公开档名（§4.8）。
      return Status::err(
          {SclErrorCode::kInvalidArgument,
           "check_chain_security: kernel security level below pipeline"});
    }
  }
  return Status::ok();
}

std::uint64_t GlobalConsistencyChallenge::derive_challenge(
    std::size_t chain_len, std::size_t total_elems) {
  // 公开派生（双方一致零通信）：链长+总元素混合（链尾挑战不需要
  // 保密性——是 MAC 开口的公开线性系数）。
  std::uint64_t r = static_cast<std::uint64_t>(chain_len) * 0x9E3779B97F4A7C15ULL;
  r ^= static_cast<std::uint64_t>(total_elems) + 0x165667B19E3779F9ULL;
  r = r * 0xBF58476D1CE4E5B9ULL;
  r ^= r >> 29;
  return r | 1ull;  // 非零挑战
}

}  // namespace sharea
