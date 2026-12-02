// runtime/material.cpp —— MaterialPool / LocalMaterialSource 实现
// （development-plan.md §5.3 机制三、§6.1-4）
#include "runtime/material.h"

#include <utility>

namespace sharea {

namespace {

// Shape 字典序（PoolKey 排序）：ndim 再逐维（Shape 运算符== 已有，无 <；
// 此处显式字典序）。公开元数据比较，非秘密。
bool shape_less(const Shape& a, const Shape& b) noexcept {
  if (a.ndim != b.ndim) {
    return a.ndim < b.ndim;
  }
  for (std::size_t i = 0; i < a.ndim; ++i) {
    if (a.dims[i] != b.dims[i]) {
      return a.dims[i] < b.dims[i];
    }
  }
  return false;
}

// LocalMaterialSource 的 acquire 派生域（内部约定：与 thread_pool 的
// kPrgDomainWorker 分域；跨实例隔离由各实例 m_parent 独立 OS 种子保证）。
constexpr std::uint32_t kMaterialGenDomain = 0x4D415452;  // "MATR"

}  // namespace

// ---- MaterialPool ----

bool MaterialPool::KeyOrder::operator()(const PoolKey& a, const PoolKey& b) const noexcept {
  if (a.first != b.first) {
    return a.first < b.first;
  }
  if (a.second != b.second) {
    return shape_less(a.second, b.second);
  }
  return false;
}

void MaterialPool::put(MaterialHandle&& handle) {
  PoolKey key{handle.type, handle.shape};
  std::lock_guard<std::mutex> lock(m_mtx);
  m_pool[std::move(key)].push_back(std::move(handle));
}

Result<MaterialHandle> MaterialPool::acquire(MaterialTypeId type, const Shape& shape) {
  std::lock_guard<std::mutex> lock(m_mtx);
  auto it = m_pool.find(PoolKey{type, shape});
  if (it == m_pool.end() || it->second.empty()) {
    // 错误信息只含公开元数据（§4.8：type 数字 + shape 数字）。
    return Result<MaterialHandle>::err(
        {SclErrorCode::kMaterialShortage, "material pool: shortage"});
  }
  // FIFO 出池（offline 产出顺序即 online 消费顺序）。
  MaterialHandle out = std::move(it->second.front());
  it->second.erase(it->second.begin());
  return Result<MaterialHandle>::ok(std::move(out));
}

std::size_t MaterialPool::stock(MaterialTypeId type, const Shape& shape) const {
  std::lock_guard<std::mutex> lock(m_mtx);
  auto it = m_pool.find(PoolKey{type, shape});
  if (it == m_pool.end()) {
    return 0;
  }
  return it->second.size();
}

// [M2] prefetch()/stats() 占位：见 material.h 接口注释（机制三演进项）。

// ---- LocalMaterialSource ----

Status LocalMaterialSource::register_generator(MaterialTypeId type, MaterialGenerator fn) {
  if (!fn) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "register_generator: null generator"});
  }
  std::lock_guard<std::mutex> lock(m_mtx);
  auto it = m_generators.find(type);
  if (it != m_generators.end()) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "register_generator: duplicate type"});
  }
  m_generators.emplace(type, std::move(fn));
  return Status::ok();
}

Result<MaterialHandle> LocalMaterialSource::acquire(MaterialTypeId type,
                                                    const Shape& shape) {
  MaterialGenerator fn;
  std::uint64_t index = 0;
  {
    std::lock_guard<std::mutex> lock(m_mtx);
    auto it = m_generators.find(type);
    if (it == m_generators.end()) {
      // 错误信息只含 type 数字（公开 id，§4.8）。
      return Result<MaterialHandle>::err(
          {SclErrorCode::kUnsupported, "local material source: generator not registered"});
    }
    fn = it->second;
    index = m_next_index++;
  }
  // 独立派生流：每次 acquire 一个 (域, index) 分片，随机流不重叠（§6.1）。
  sharea::crypto::prg::Prg child = m_parent.derive_child(kMaterialGenDomain, index);
  MaterialHandle out = fn(child, shape);
  // type 回填：generator 契约只负责 data/shape（不理解注册 id 体系——
  // type 由 source 语义回填，注册方与消费方经同一 id 体系对齐）。
  out.type = type;
  return Result<MaterialHandle>::ok(std::move(out));
}

}  // namespace sharea
