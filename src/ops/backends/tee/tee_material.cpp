// ops/backends/tee/tee_material.cpp —— 模拟 TEE 物料源实现（M4-6.5-6）。
// 协议/部署口径见 tee_material.h 头注。
#include "ops/backends/tee/tee_material.h"

#include "crypto/prg/prg.h"
#include "share/triple.h"

namespace sharea::ops::backends::tee {

std::uint64_t tee_mac_signature(const std::uint64_t* data, std::size_t n,
                                  std::uint64_t alpha) {
  // MAC 链（简化 MAC：链式乘加——确定性、全域覆盖；模拟 TEE 语义够用，
  // 真部署换 HMAC-α 或硬件签名）。
  std::uint64_t acc = alpha;
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘加（MAC 链），有意环绕。
    acc = acc * 0x9E3779B97F4A7C15ULL + data[i] + i;
  }
  return acc ^ (acc >> 32);
}

TeeMaterialSource::TeeMaterialSource(std::uint64_t deploy_seed) {
  // 部署种子派生 α（同 mac bootstrap 派生风格——进程内私有）。
  std::uint64_t a = deploy_seed * 0xBF58476D1CE4E5B9ULL;
  a ^= a >> 31;
  a *= 0x94D049BB133111EBULL;
  a ^= a >> 32;
  m_alpha = a;
}

TeeMaterialSource::~TeeMaterialSource() = default;

Result<MaterialHandle> TeeMaterialSource::acquire(MaterialTypeId type,
                                                   const Shape& shape) {
  if (shape.ndim != 1) {
    return Result<MaterialHandle>::err(
        {SclErrorCode::kInvalidArgument, "tee source: ndim != 1"});
  }
  const std::size_t n = shape.dims[0];
  if (n == 0) {
    return Result<MaterialHandle>::err(
        {SclErrorCode::kInvalidArgument, "tee source: empty shape"});
  }
  // 模拟 TEE 生成（进程内隔离模块语义）：Prg 流经 α 域派生（不可外部
  // 重放——α 私有——OS 熵源种子的 derive_child 域分片）。
  if (type != sharea::share::triple_material_type()) {
    return Result<MaterialHandle>::err(
        {SclErrorCode::kUnsupported, "tee source: type not supported (triple first)"});
  }
  // triple 数据布局（share/triple.h 契约：3 段 [a,b,c]——TEE 产出
  // dealer 视角明文关系；调用方（2PC/3PC 编排）自行拆分份额化。
  auto base = sharea::crypto::prg::Prg();  // OS 熵源（TEE 语义：模块内）
  // α 域分片（隔离流——derive_child(domain=低 32 位 α)）。
  auto prg = base.derive_child(
      static_cast<unsigned>(m_alpha & 0xFFFFFFFFull), m_alpha);
  MaterialHandle h;
  h.type = type;
  h.shape = shape;
  h.data.resize(3 * n);
  std::vector<std::uint64_t> a(n), b(n);
  prg.fill(a.data(), n);
  prg.fill(b.data(), n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘法（TEE 内 triple 关系 c=ab），有意环绕。
    h.data[i] = a[i];
    h.data[n + i] = b[i];
    h.data[2 * n + i] = a[i] * b[i];
  }
  // 签名写入 mac_placeholder（机制三 [M4] 预留字段正式启用——
  // 单元素签名的简化：对 data 全链签）。
  h.mac_placeholder = tee_mac_signature(h.data.data(), 3 * n, m_alpha);
  return Result<MaterialHandle>::ok(std::move(h));
}

Status TeeMaterialSource::verify_signature(const MaterialHandle& handle,
                                             std::uint64_t alpha) {
  const std::size_t n = handle.data.size();
  if (n == 0) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "tee verify: empty handle"});
  }
  const std::uint64_t sig = tee_mac_signature(handle.data.data(), n, alpha);
  if (sig != handle.mac_placeholder) {
    // 消息不含数据内容（§4.8）。
    return Status::err({SclErrorCode::kVerificationFailed,
                        "tee verify: signature mismatch"});
  }
  return Status::ok();
}

}  // namespace sharea::ops::backends::tee
