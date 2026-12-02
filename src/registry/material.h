// registry/material.h —— 物料池抽象的纯数据类型（development-plan.md §5.3 机制三）
//
// 零上层依赖：只 include 标准库与 src/utils（utils 与 registry 同为中性基础层，
// 任务 6.1-2 依赖决策）。禁止 include share/ops/runtime/api 任何头。
//
// 要点（主文档 §5.3-3）：
// - MaterialTypeId：由各后端/协议方向 registry 注册 id，runtime 不理解语义；
// - MaterialHandle：物料句柄，Payload 为秘密数据——一律 SecretVec
//   （SecureZeroAllocator，coding-standard §4.2：裸 std::vector<uint64_t> 禁止
//   存秘密）；预留 MAC 字段（机制三注释，M4 替换为完整认证结构）；
// - IMaterialSource：物料来源抽象（本地生成/TEE/文件/网络）。
#ifndef SHAREA_REGISTRY_MATERIAL_H_
#define SHAREA_REGISTRY_MATERIAL_H_

#include <cstdint>
#include <string_view>
#include <vector>

#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea {

// 物料类型 id：uint32_t，由注册方声明（development-plan.md §5.3 机制三）。
// 语义归属注册方（如 crypto/fss 注册 "fss.dcf.key"）；runtime 只管池化/调度/计量。
enum MaterialTypeId : std::uint32_t {
  kMaterialTypeInvalid = 0,  // 零值保留：未初始化/非法
  // 注册 id 从 1 起顺序分配（见 register_material_type）。
};

// 可测试的注册入口：名字到 id 唯一映射；重复名字/空名字返回错误（不 abort）；
// 新名字分配下一个顺序 id（1 起）。测试走此版本。
[[nodiscard]] Result<MaterialTypeId> register_material_type_checked(std::string_view name);

// 生产入口：register_material_type_checked 失败时 abort 带诊断
// （coding-standard §5.1 panic 白名单：注册表名字冲突是初始化期编程错误）。
MaterialTypeId register_material_type(std::string_view name);

// 形状描述：维度数 ≤4，每维 uint32_t。
struct Shape {
  static constexpr std::size_t kMaxDims = 4;

  std::uint32_t dims[kMaxDims] = {0, 0, 0, 0};
  std::size_t ndim = 0;  // 有效维度数（0 = 标量，1 = 向量，...）

  // 元素总数（各有效维乘积）。元素计数用 size_t 计算；维数 ≤4 且每维
  // uint32_t，真实物料形状远达不到 size_t 上限——本函数不做环绕语义
  // （无 SCL_WRAPAROUND：非环运算，溢出即编程错误，由调用方形状合理性保证）。
  std::size_t num_elements() const noexcept {
    std::size_t n = 1;
    for (std::size_t i = 0; i < ndim; ++i) {
      n *= static_cast<std::size_t>(dims[i]);
    }
    return n;
  }

  friend bool operator==(const Shape& a, const Shape& b) noexcept {
    if (a.ndim != b.ndim) {
      return false;
    }
    for (std::size_t i = 0; i < a.ndim; ++i) {
      if (a.dims[i] != b.dims[i]) {
        return false;
      }
    }
    return true;
  }

  friend bool operator!=(const Shape& a, const Shape& b) noexcept { return !(a == b); }
};

// 物料句柄：一单位离线预处理产物（如一份 Beaver triple、一组 FSS key）。
//
// - data：秘密数据，SecretVec（§4.2：析构/deallocate 前自动清零；move 后源
//   由 SecretVec 的 move 语义处理——std::vector move 接管缓冲区，源置空，
//   无残留双份）；
// - mac_placeholder：MAC 字段预留（主文档 §5.3 机制三注释：`/* MAC 字段 [M4] */`）。
//   M4 替换为完整认证结构（AuthenticatedShare/MAC 链）。
struct MaterialHandle {
  MaterialTypeId type = kMaterialTypeInvalid;
  Shape shape;
  SecretVec data;
  std::uint64_t mac_placeholder = 0;  // [M4] MAC 字段预留（机制三）
};

// 物料来源抽象（主文档 §5.3 机制三）。
//
// M1 用 LocalMaterialSource（协议自产）；M4 的 TEE 预处理后端 = 新增
// TeeMaterialSource（Otak 思想的接口化落点）——在线阶段代码完全不变。
//
// 接口演进预留（机制三原文：接口注释预留）：
// - 预取 prefetch(MaterialTypeId, Shape, count)（M2：调度器按序预取）；
// - 计量 stats()（M2：池化命中率/生成字节数对账，§4.7 物料对账审计）；
// - 并发契约（M2：多线程 acquire 的顺序一致性约定）。
class IMaterialSource {
 public:
  virtual ~IMaterialSource() = default;

  // 获取一份指定类型/形状的物料。M1 同步语义（阻塞直到产出）。
  // 失败（类型未注册/来源耗尽）返回 Result err。
  virtual Result<MaterialHandle> acquire(MaterialTypeId type, const Shape& shape) = 0;
};

}  // namespace sharea

#endif  // SHAREA_REGISTRY_MATERIAL_H_
