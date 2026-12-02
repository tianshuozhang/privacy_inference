// registry/backend.h 对应实现：注册表容器（development-plan.md §5.3 机制一）。
#include "registry/backend.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace sharea {

std::size_t BackendIdHash::operator()(const BackendId& id) const noexcept {
  // hash 组合（boost::hash_combine 风格；仅用于注册表 key，无安全语义）。
  std::size_t h = std::hash<std::string>{}(id.op_name);
  h ^= std::hash<std::string>{}(id.backend_name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

namespace {

// 注册表条目：meta + 工厂。
struct RegistryEntry {
  BackendMeta meta;
  BackendFactory factory;  // 可为空（仅登记元数据）
};

// 注册表单例：C++11 magic static（coding-standard §6.4：禁双检锁）。
// 返回引用（进程生命周期存储），避免静态析构顺序问题（注册发生在 main 前）。
std::unordered_map<BackendId, RegistryEntry, BackendIdHash>& registry_instance() {
  static std::unordered_map<BackendId, RegistryEntry, BackendIdHash> instance;
  return instance;
}

// 注册表互斥锁单例（与 registry_instance 同生命周期策略）。
std::mutex& registry_mutex() {
  static std::mutex m;
  return m;
}

}  // namespace

Status register_backend_checked(BackendMeta meta, BackendFactory factory) {
  if (meta.id.op_name.empty() || meta.id.backend_name.empty()) {
    return Status::err({SclErrorCode::kInvalidArgument,
                       "register_backend: empty op_name or backend_name"});
  }
  std::lock_guard<std::mutex> lock(registry_mutex());
  auto& reg = registry_instance();
  // 名字冲突检测：重复 id 是初始化期编程错误（主文档 §5.3-1）。
  if (reg.find(meta.id) != reg.end()) {
    // 消息只含公开上下文（§4.8：backend 名允许输出；无秘密字段）。
    return Status::err({SclErrorCode::kUnsupported,
                       "register_backend: duplicate backend id (op=" + meta.id.op_name +
                           ", backend=" + meta.id.backend_name + ")"});
  }
  // 先复制 key，再 move meta：emplace 参数求值顺序下，若直接以
  // std::move(meta.id) 作 key、RegistryEntry{std::move(meta), ...} 作 value，
  // 临时对象的构造会先于 key 的实际构造把 meta.id 移空——键变为空串
  // （NCS 实测踩中：lookup 永远 miss）。key 先行拷贝隔离两条 move 路径。
  BackendId key = meta.id;
  reg.emplace(std::move(key), RegistryEntry{std::move(meta), std::move(factory)});
  return Status::ok();
}

void register_backend(BackendMeta meta, BackendFactory factory) {
  Status s = register_backend_checked(std::move(meta), std::move(factory));
  if (s.is_err()) {
    // panic 白名单（§5.1）：注册表名字冲突。消息无秘密（§4.8）。
    std::fprintf(stderr, "FATAL: %s\n", s.error().msg.c_str());
    std::abort();
  }
}

const BackendMeta* lookup(std::string_view op_name, std::string_view backend_name) {
  // BackendId 以 std::string 为 key，此处构造临时 key 做查找（注册表为冷路径，
  // 无性能约束；避免 heterogeneous lookup 的自定义透明 hash 复杂度）。
  BackendId key{std::string(op_name), std::string(backend_name)};
  std::lock_guard<std::mutex> lock(registry_mutex());
  const auto& reg = registry_instance();
  auto it = reg.find(key);
  if (it == reg.end()) {
    return nullptr;
  }
  return &it->second.meta;
}

Result<IBackendKernel*> make_kernel(const BackendMeta& meta) {
  BackendId key{meta.id.op_name, meta.id.backend_name};
  std::lock_guard<std::mutex> lock(registry_mutex());
  const auto& reg = registry_instance();
  auto it = reg.find(key);
  if (it == reg.end()) {
    return Result<IBackendKernel*>::err(
        {SclErrorCode::kUnsupported,
         "make_kernel: backend not registered (op=" + key.op_name +
             ", backend=" + key.backend_name + ")"});
  }
  if (!it->second.factory) {
    return Result<IBackendKernel*>::err(
        {SclErrorCode::kUnsupported,
         "make_kernel: backend has no factory (op=" + key.op_name +
             ", backend=" + key.backend_name + ")"});
  }
  IBackendKernel* kernel = it->second.factory();
  if (kernel == nullptr) {
    return Result<IBackendKernel*>::err(
        {SclErrorCode::kInternal,
         "make_kernel: factory returned null (op=" + key.op_name +
             ", backend=" + key.backend_name + ")"});
  }
  return Result<IBackendKernel*>::ok(kernel);
}

std::vector<BackendMeta> list_backends(std::string_view op_name) {
  std::lock_guard<std::mutex> lock(registry_mutex());
  std::vector<BackendMeta> out;
  for (const auto& [id, entry] : registry_instance()) {
    if (op_name.empty() || id.op_name == op_name) {
      out.push_back(entry.meta);
    }
  }
  return out;
}

void reset_registry_for_test() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  registry_instance().clear();
}

}  // namespace sharea
