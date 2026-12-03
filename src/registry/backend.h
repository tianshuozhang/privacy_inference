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
#ifndef SHAREA_REGISTRY_BACKEND_H_
#define SHAREA_REGISTRY_BACKEND_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include "utils/result.h"

namespace sharea {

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

// CostModel（债务批次 3 校准，2026-12-03）：通信量/时延系数 + 离线/在线拆分。
// 全部为无量纲系数，语义冻结如下（M2+ 调度器按此消费）：
// - comm_online/comm_offline：在线/离线通信量系数，**基线 = matmul-ot**
//   （同形状实测在线字节 / matmul-ot 同形状在线字节；matmul-ot ≡ 1.0）。
//   matmul-ot 64x64x64 实测在线 131072 B（benchmarks/results/matmul_ncs_aarch64.json，
//   scl-bench/1.0，NCS aarch64、SimChannel 双方合计口径）。
// - lat_online：在线时延系数，基准 = matmul-ot 64x64x64 实测 345 µs（同上
//   数据源；各后端同"元素量级代表性形状"实测 online 时延 / 345 µs，跨形状
//   时系数按每元素归一）。
// 系数是相对量级排序用途（调度器粗排），非精确预测——WAN 场景（netem 塑形）
// 下通信/时延占比变化未入模（M2+ WAN 基准数据接入后再校准）。
// 各后端 meta() 的填写值头注逐一注明数据来源 benchmark 文件与形状。
struct CostModel {
  double comm_online = 0.0;   // 在线通信量系数（基线 = matmul-ot 同形状实测）
  double comm_offline = 0.0;  // 离线通信量系数（dealer 模式 M1 记 0——真实离线
                              // 交互（IKNP/OT 扩展）M2 接入后按实测填）
  double lat_online = 0.0;   // 在线时延系数（基准 = matmul-ot 64³ 345 µs）
  double lat_offline = 0.0;  // 离线时延系数（dealer 不计时延，M1 记 0）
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
//
// M1-6.1-7 落地修订（两项，报告声明）：
// 1. online 返回 Result<std::vector<Share>>（原 std::vector<Share> 无错误
//    通道——协议经 IChannel 的可预期失败（kChannelClosed/kMaterialShortage）
//    无法上报；§5.5 错误处理"全部用 Result<T>"）；
// 2. 新增虚函数 bind(const void* params)：工厂无参（BackendFactory 契约），
//    kernel 需要算子形状等构造参数——经 bind 以类型擦除（registry 不能
//    include 各算子的 params 类型）传递，默认实现拒绝（未绑定 kernel 的
//    offline/online 返回 kUnsupported）。params 指向调用方栈上对象，
//    bind 调用内完成拷贝（生命周期契约）。
class IBackendKernel {
 public:
  virtual ~IBackendKernel() = default;

  // 参数绑定（工厂构造后、offline 前；实现拷贝所需参数）。
  // params：算子特定参数结构指针（如 ops::MatMulShape——实现侧 down cast；
  // 不匹配返回 kInvalidArgument）。默认实现：无参后端无需绑定。
  [[nodiscard]] virtual Status bind(const void* /*params*/) {
    return Status::ok();
  }

  // 离线阶段：输入无关的预处理（物料生成经 MaterialPool）。
  virtual Status offline(PartyCtx& /*ctx*/, MaterialPool& /*pool*/) = 0;

  // 在线阶段：多输入 + 输入形态描述（InputArg 携带 InputKind，
  // 主文档 §5.5 冻结签名）。返回输出份额列表（单输出 kernel 为
  // 单元素 vector；Result：§5.5 错误处理）。
  [[nodiscard]] virtual Result<std::vector<Share>> online(
      PartyCtx& /*ctx*/, const InputArg* /*args*/, std::size_t /*n*/) = 0;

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

}  // namespace sharea

// ---- 注册宏（coding-standard.md §4.7）----
//
// 只允许在 .cpp 文件使用（ops/backends/<proto>/ 的非头文件；§4.7 原文：
// REGISTER_BACKEND 只允许出现在 ops/backends/<proto>/ 的 .cpp）。
// 宏无法直接约束使用位置（static_assert 无法检测翻译单元类型），以下以
// 命名约束 + 注释声明：违规使用由 review + tools/check-deps.sh 家族检查。
//
// 用法（ops/backends/ot/matmul_ot.cpp）：
//   SCL_REGISTER_BACKEND("matmul", "ot", MatMulOtBackend)
//
// 实现注记（M1-6.1-7 NCS 实测修正）：op/proto 是**字符串字面量**（BackendId
// 的 std::string 字段构造需要），不能参与 ## token 拼接（"..." 不是有效
// preprocessing token）——自注册对象的唯一名改用 __LINE__ 拼接（同 TU 内
// 一次注册一行，唯一性足够；跨 TU 在匿名 namespace 内隔离）。
//
// SecurityLevel/auth_compat 由实现方在 Class::meta() 返回（注册时的
// BackendMeta.security 默认 SemiHonest——默认即 M1 基线不会静默降级；
// **M4-6.5-3 修正**：注册副本改为经临时实例捕获 Class::meta() 的完整值
// （原宏只填 id，security/auth_compat 落默认值——注册表 SecurityLevel
// 元数据失真，破坏 §5.3 机制一"调度器拒绝 semi-honest 后端混入恶意管线"
// 的前置）。要求 Class 默认构造轻量（meta 纯数据返回）。
#define SCL_REGISTER_BACKEND(op, proto, Class)                                           \
  namespace {                                                                            \
  struct SclAutoRegister_##__LINE__ {                                                   \
    SclAutoRegister_##__LINE__() {                                                       \
      ::sharea::BackendMeta scl_meta;                                                       \
      {                                                                                  \
        Class scl_probe;                                                                 \
        scl_meta = scl_probe.meta();                                                      \
      }                                                                                  \
      scl_meta.id = ::sharea::BackendId{op, proto};                                         \
      ::sharea::register_backend(std::move(scl_meta), []() -> ::sharea::IBackendKernel* {      \
        return new Class();                                                              \
      });                                                                                \
    }                                                                                    \
  } scl_auto_register_##__LINE__;                                                        \
  }  // namespace
// 注意：宏名 REGISTER_BACKEND 是主文档 §5.3 冻结名，带 SCL_ 前缀落地
// （coding-standard §2.1：宏必须带 SCL_ 前缀）。文档名与代码名映射记录于
// PROGRESS.md 决策日志。

#endif  // SHAREA_REGISTRY_BACKEND_H_
