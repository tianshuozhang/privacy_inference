// registry/backend.h —— 后端注册表：纯数据类型 + 注册表容器（development-plan.md §5.3 机制一）
//
// 零上层依赖：只 include 标准库与 src/utils（utils 与 registry 同为中性基础层，
// 见任务 6.1-2 依赖决策）。禁止 include share/ops/runtime/api 任何头
// （tools/check-deps.sh 检查）。
//
// 要点（主文档 §5.3-1）：
// - BackendId = (op_name, backend_name)；BackendMeta 携带 SecurityLevel（M4 调度器
//   据此过滤，拒绝 semi-honest 后端混入恶意管线——防静默降级安全）；
// - 注册表：C++11 magic static 单例（coding-standard §6.4：禁双检锁）、写锁
//   std::mutex、重复 id 注册 abort 带诊断（§5.1 panic 白名单）；
// - 注册宏 REGISTER_BACKEND 只允许在 .cpp 使用（§4.7）。
#ifndef SCL_REGISTRY_BACKEND_H_
#define SCL_REGISTRY_BACKEND_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include "utils/result.h"

namespace scl {

// ---- 前置声明：上层类型只以引用/指针出现在接口边界（§2.2 前向声明规则）----
// PartyCtx/MaterialPool 属 runtime/，InputArg/Share 属 runtime/share 类型擦除层，
// 均尚未实现（M1-6.1-4 起）。registry 零上层依赖不能 include 它们的头，
// 接口边界用前置声明 + 引用/指针（coding-standard §2.2：前向声明只用于
// 指针/引用场景——本处即该场景）。实现方 TU include 完整头后即可调用成员。
class PartyCtx;
class MaterialPool;
struct InputArg;
struct Share;

// 威胁模型声明（development-plan.md §5.3 机制一）。M4 调度器据此过滤。
enum class SecurityLevel : std::uint8_t {
  kSemiHonest,
  kCovert,
  kMaliciousAbort,
  kMalicious,
};

// 后端支持的认证等级（主文档机制二：Plain | Mac[M4] | Zk[M4]）。
enum class AuthId : std::uint8_t {
  kPlain,  // M1 唯一实现档
  kMac,    // [M4] SPDZ 式 global MAC
  kZk,     // [M4] ZK 一致性证明
};

// CostModel（占位结构，M2 调度器用）：通信量/时延系数 + 离线/在线拆分。
// 全部为无量纲系数，语义由 M2 调度器定义；M1 仅作为元数据透传。
struct CostModel {
  double comm_online = 0.0;   // 在线通信量系数（相对基线）
  double comm_offline = 0.0;  // 离线通信量系数
  double lat_online = 0.0;   // 在线时延系数
  double lat_offline = 0.0;  // 离线时延系数
};

// 后端标识：(算子名, 后端名)，如 ("matmul", "he")。
struct BackendId {
  std::string op_name;
  std::string backend_name;

  friend bool operator==(const BackendId& a, const BackendId& b) noexcept {
    return a.op_name == b.op_name && a.backend_name == b.backend_name;
  }

  friend bool operator!=(const BackendId& a, const BackendId& b) noexcept {
    return !(a == b);
  }
};

// BackendId 的 std::hash 特化（注册表 key）。
struct BackendIdHash {
  std::size_t operator()(const BackendId& id) const noexcept;
};

// 后端元数据：注册时声明，调度器/benchmark 框架消费。
struct BackendMeta {
  BackendId id;
  SecurityLevel security = SecurityLevel::kSemiHonest;
  AuthId auth_compat = AuthId::kPlain;
  CostModel cost;
};

// IBackendKernel：协议×算子组合体的抽象基类（主文档 §5.3 机制一）。
//
// 接口边界类型擦除说明：offline/online 的 PartyCtx&/MaterialPool& 为前置声明
// 类型（见文件头）；online 多输入签名按机制一为
//   online(PartyCtx&, gsl::span<const InputArg>)
// 但 registry 零依赖不引入 gsl——本接口边界特例采用
//   online(PartyCtx&, const InputArg* args, std::size_t n)
// （指针 + 计数；理由：接口边界本就需要类型擦除，指针长度显式可 grep，
// 不把 gsl 依赖引入中性层；M3 统一评估 span 接入后再迁移）。
class IBackendKernel {
 public:
  virtual ~IBackendKernel() = default;

  // 离线阶段：输入无关的预处理（物料生成经 MaterialPool）。
  virtual Status offline(PartyCtx& /*ctx*/, MaterialPool& /*pool*/) = 0;

  // 在线阶段：多输入 + 输入形态描述（InputArg 携带 InputKind，
  // 主文档 §5.5 冻结签名）。返回输出份额列表。
  virtual std::vector<Share> online(PartyCtx& /*ctx*/, const InputArg* /*args*/,
                                    std::size_t /*n*/) = 0;

  virtual BackendMeta meta() const = 0;
};

// 后端工厂函数类型：构造一个 kernel 实例（所有权归调用方）。
using BackendFactory = std::function<IBackendKernel*()>;

// ---- 注册表全局接口（实现见 backend.cpp）----

// 可测试的注册入口：重复 id 返回错误（不 abort）；测试走此版本。
// factory 允许为空（仅登记元数据，benchmark 枚举场景）。
[[nodiscard]] Status register_backend_checked(BackendMeta meta, BackendFactory factory);

// 生产入口：register_backend_checked 失败时 abort 带诊断（coding-standard §5.1
// panic 白名单：注册表名字冲突是初始化期编程错误）。
void register_backend(BackendMeta meta, BackendFactory factory);

// 查询：按 (算子名, 后端名) 精确查找；未找到返回 nullptr（非错误路径——
// "后端不存在"是调用方可预期分支，指针空值语义足够；构造完整 kernel 的
// 上层封装返回 Result）。
const BackendMeta* lookup(std::string_view op_name, std::string_view backend_name);

// 工厂调用：构造 kernel 实例；meta 未注册或 factory 为空返回错误。
[[nodiscard]] Result<IBackendKernel*> make_kernel(const BackendMeta& meta);

// 枚举：某算子的全部已注册后端（benchmark 框架遍历用）。返回拷贝，
// 避免跨锁暴露内部存储引用。
std::vector<BackendMeta> list_backends(std::string_view op_name);

// 共享库场景显式入口预留（主文档 §5.3-1：静态链接为主；共享库时链接器
// 可能丢弃未被引用 TU 的自注册对象，由集成方显式调用 register_all_<lib>()，
// 其实现即逐个调用 register_backend——本函数为该模式的锚点文档）。
// M1 不实现具体入口（无共享库构建目标）。

// 仅供测试：清空注册表（进程内重置；非线程安全窗口由测试单线程保证）。
void reset_registry_for_test();

}  // namespace scl

// ---- 注册宏（coding-standard.md §4.7）----
//
// 只允许在 .cpp 文件使用（ops/backends/<proto>/ 的非头文件；§4.7 原文：
// REGISTER_BACKEND 只允许出现在 ops/backends/<proto>/ 的 .cpp）。
// 宏无法直接约束使用位置（static_assert 无法检测翻译单元类型），以下以
// 命名约束 + 注释声明：违规使用由 review + tools/check-deps.sh 家族检查。
//
// 用法（ops/backends/he/he_matmul.cc）：
//   REGISTER_BACKEND("matmul", "he", HeMatMulBackend)
//
// 展开为静态存储期自注册对象：构造时调用 scl::register_backend（重复 id
// abort 带诊断，§5.1 panic 白名单）。
#define SCL_REGISTER_BACKEND(op, proto, Class)                                    \
  namespace {                                                                     \
  struct SclAutoRegister_##op##_##proto {                                         \
    SclAutoRegister_##op##_##proto() {                                            \
      ::scl::BackendMeta scl_meta;                                                \
      scl_meta.id = ::scl::BackendId{#op, #proto};                               \
      /* SecurityLevel/auth_compat 由实现方在此后追加赋值（默认 SemiHonest */      \
      /* 不会静默降级——默认即 M1 基线；M4 起注册处必须显式声明） */                 \
      ::scl::register_backend(std::move(scl_meta), []() -> ::scl::IBackendKernel* { \
        return new (Class)();                                                     \
      });                                                                          \
    }                                                                               \
  } scl_auto_register_##op##_##proto;                                              \
  }  // namespace
// 注意：宏名 REGISTER_BACKEND 是主文档 §5.3 冻结名，带 SCL_ 前缀落地
// （coding-standard §2.1：宏必须带 SCL_ 前缀）。文档名与代码名映射记录于
// PROGRESS.md 决策日志。

#endif  // SCL_REGISTRY_BACKEND_H_
