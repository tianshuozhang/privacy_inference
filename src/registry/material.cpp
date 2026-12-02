// registry/material.h 对应实现：物料类型注册表（名字 -> id 唯一映射）。
#include "registry/material.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace sharea {

namespace {

// 物料类型注册表单例：C++11 magic static（coding-standard §6.4：禁双检锁）。
std::unordered_map<std::string, std::uint32_t>& material_name_registry() {
  static std::unordered_map<std::string, std::uint32_t> instance;
  return instance;
}

std::mutex& material_registry_mutex() {
  static std::mutex m;
  return m;
}

}  // namespace

Result<MaterialTypeId> register_material_type_checked(std::string_view name) {
  if (name.empty()) {
    return Result<MaterialTypeId>::err(
        {SclErrorCode::kInvalidArgument, "register_material_type: empty name"});
  }
  std::lock_guard<std::mutex> lock(material_registry_mutex());
  auto& reg = material_name_registry();
  auto it = reg.find(std::string(name));
  if (it != reg.end()) {
    // 名字唯一映射：已注册名字返回既有 id（幂等重注册——同库后端可重复注册
    // 同一物料类型名，映射到同一 id）。
    return Result<MaterialTypeId>::ok(static_cast<MaterialTypeId>(it->second));
  }
  // id 分配：顺序 +1，与已注册名字条数单调；1 起（0 保留 kMaterialTypeInvalid）。
  // uint32_t 溢出（40 亿+物料类型）非真实场景，强转前检查上界防御。
  if (reg.size() >= 0xffffffffu) {
    return Result<MaterialTypeId>::err(
        {SclErrorCode::kUnsupported, "register_material_type: id space exhausted"});
  }
  const std::uint32_t next_id = static_cast<std::uint32_t>(reg.size()) + 1;
  reg.emplace(std::string(name), next_id);
  return Result<MaterialTypeId>::ok(static_cast<MaterialTypeId>(next_id));
}

MaterialTypeId register_material_type(std::string_view name) {
  Result<MaterialTypeId> r = register_material_type_checked(name);
  if (r.is_err()) {
    // panic 白名单（§5.1）：注册表名字冲突/非法注册是初始化期编程错误。
    // 消息无秘密（§4.8）。
    std::fprintf(stderr, "FATAL: %s\n", r.error().msg.c_str());
    std::abort();
  }
  return r.value();
}

}  // namespace sharea
