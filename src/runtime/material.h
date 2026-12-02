// runtime/material.h —— 物料池与本地物料源（development-plan.md §5.3 机制三、
// §5.5 接口契约、§6.1-4）
//
// 职责宪章（§5.2）：runtime 负责物料池（**类型擦除池化/调度/计量**）——
// **不理解物料语义**（MaterialType 由注册方定义 id）。本头两个组件：
//
// 1. MaterialPool：按 (type, shape) 键池化的类型擦除物料池；
//    - put(MaterialHandle&&)：入池（协议 offline 阶段产出物料的去向）；
//    - acquire(type, shape)：取一份（空池返回 kMaterialShortage）；
//    - prefetch()/stats()：占位注释（机制三：M2 演进——调度器按序预取与
//      池化命中率/生成字节数对账，§4.7 物料对账审计）；
//    - 线程契约（§6.2）：acquire 出去的 handle 归调用线程所有（所有权
//      转移；禁止跨线程共享读写）；池自身内部加锁（offline/online 可能
//      来自不同调用线程的最小安全面）。
//
// 2. LocalMaterialSource：IMaterialSource 的本地实现——持有**generator
//    回调注册表**（type -> generator(Prg&, Shape) -> MaterialHandle）；
//    runtime 不理解语义只透传——generator 由 share/ops 层在初始化时注册
//    （本任务先提供注册接口 register_generator，测试用假 generator 验证；
//    真协议 generator 由 6.1-5/6.1-6 任务接入）。
//
// 依赖方向（§5.1）：runtime 依赖 crypto/prg（仅基础件）+ registry——
// 本头 include registry/material.h（纯数据类型）与 crypto/prg/prg.h
// （generator 签名的 Prg 参数）。禁止 include share/ops/api。
#ifndef SHAREA_RUNTIME_MATERIAL_H_
#define SHAREA_RUNTIME_MATERIAL_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"
#include "registry/material.h"
#include "utils/result.h"

namespace sharea {

// 物料生成函数：由协议层（share/ops）注册；runtime 只透传不解释。
// prg 为调用方提供的独立 Prg（随机性唯一来源 sharea::crypto::prg，§4.3）。
using MaterialGenerator =
    std::function<MaterialHandle(sharea::crypto::prg::Prg&, const Shape&)>;

// ---- MaterialPool：类型擦除物料池（主文档 §5.5 冻结接口）----
//
// 池化键 = (MaterialTypeId, Shape)；同键物料 FIFO 出池（offline 产出顺序
// 即 online 消费顺序——协议对账的确定性基础）。
class MaterialPool {
 public:
  // put：入池（handle 的 data 为 SecretVec，move 转移所有权——§6.2）。
  void put(MaterialHandle&& handle);

  // acquire：取一份（键精确匹配 type + shape）。空池返回
  // kMaterialShortage（错误信息只含 type/shape 公开元数据，§4.8）。
  [[nodiscard]] Result<MaterialHandle> acquire(MaterialTypeId type, const Shape& shape);

  // 池内某键库存量（计量辅助；公开元数据）。
  std::size_t stock(MaterialTypeId type, const Shape& shape) const;

  // [M2] 预取接口占位（机制三：调度器按序预取——本任务不实现，
  // 接口签名 M2 调度器设计时冻结）。
  // void prefetch(MaterialTypeId type, const Shape& shape, std::size_t count);

  // [M2] 计量接口占位（机制三：池化命中率/生成字节数对账，§4.7——
  // 本任务不实现，M2 与 Scheduler 协同设计时冻结）。
  // struct MaterialPoolStats { ... };
  // MaterialPoolStats stats() const;

 private:
  // 池键：type + shape（Shape 无 hash 定制——用 std::map 序（字典序：
  // ndim 再逐维）；池操作非热路径（offline 阶段），树查找可接受）。
  using PoolKey = std::pair<MaterialTypeId, Shape>;
  using PoolBucket = std::vector<MaterialHandle>;

  struct KeyOrder {
    bool operator()(const PoolKey& a, const PoolKey& b) const noexcept;
  };

  mutable std::mutex m_mtx;
  std::map<PoolKey, PoolBucket, KeyOrder> m_pool;
};

// ---- LocalMaterialSource：IMaterialSource 本地实现（机制三 M1 档）----
//
// 持有 generator 注册表：acquire(type, shape) 时查注册表——有 generator
// 即生成一份（经内部独立 Prg；随机性唯一来源 §4.3），无注册返回
// kUnsupported（错误信息只含 type 数字，§4.8）。
//
// 边界声明（"不理解物料语义"）：generator 的语义（生成什么、shape 意味着
// 什么、data 布局）全部归属注册方；本类只做"注册表查找 + 透传调用 + 把
// 产物给调用方"。Prg 域分片：每次 acquire 用独立 derive_child 流
// （index 单调递增），两次 acquire 的随机流不重叠。
class LocalMaterialSource final : public IMaterialSource {
 public:
  LocalMaterialSource() = default;

  // 注册 generator（type -> fn）。重复注册同一 type 是初始化期编程错误：
  // 返回错误（checked 语义；调用方决定 abort/处理——与 backend 注册
  // 一致的双入口模式由调用方包）。
  [[nodiscard]] Status register_generator(MaterialTypeId type, MaterialGenerator fn);

  // IMaterialSource::acquire：无 generator 返回 kUnsupported；
  // generator 抛出/返回前失败无法发生（签名无错误通道——generator 内部
  // 只能失败于内存分配，即 std::bad_alloc = 环境错误，不捕获）。
  [[nodiscard]] Result<MaterialHandle> acquire(MaterialTypeId type,
                                               const Shape& shape) override;

 private:
  mutable std::mutex m_mtx;
  std::map<MaterialTypeId, MaterialGenerator> m_generators;
  // acquire 流派生父 Prg（OS 种子；acquire 内 derive_child 分片）。
  sharea::crypto::prg::Prg m_parent;
  std::uint64_t m_next_index = 0;  // acquire 派生索引（公开计数值）
};

}  // namespace sharea

#endif  // SHAREA_RUNTIME_MATERIAL_H_
