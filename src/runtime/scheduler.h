// runtime/scheduler.h —— 两阶段调度器（占位骨架，development-plan.md §6.1-4）
//
// 状态：**接口骨架占位**——两阶段调度器本体为 M2 任务（§6.3 前无调度逻辑；
// M4 扩展为全局一致性校验框架 + SecurityLevel 过滤，§6.5-7）。
//
// 职责宪章（§5.2）：runtime 负责两阶段调度——编排 kernel 链的 offline
// （物料生成）与 online（轻量交互）两阶段执行。M1 无调度逻辑（kernel 直接
// 调用 offline/online），本骨架冻结接口形状，M2 实现时不动上层调用方。
//
// 接口形状（依据主文档 §5.5 ops 契约：kernel.offline(party, pool) /
// kernel.online(party, args)——调度器按链组织）：
//   Scheduler::run_offline(span kernels)：按链序执行各 kernel 的 offline；
//   Scheduler::run_online(span kernels)：按链序执行各 kernel 的 online。
#ifndef SHAREA_RUNTIME_SCHEDULER_H_
#define SHAREA_RUNTIME_SCHEDULER_H_

namespace sharea {

// IBackendKernel 前置声明（registry/backend.h；此处仅接口边界引用，
// scheduler.h 自包含原则下 M2 实现时再 include——占位骨架不引入依赖）。
class IBackendKernel;

// [M2] 两阶段调度器（接口骨架；实现见 §6.3+ 任务）。
// class Scheduler {
//  public:
//   explicit Scheduler(Party& party, MaterialPool& pool);
//
//   // 离线阶段：按链序执行 kernels 的 offline(party, pool)。
//   // M2：物料预取调度（prefetch 与 MaterialPool M2 接口协同）。
//   Status run_offline(/* span of IBackendKernel* */);
//
//   // 在线阶段：按链序执行 kernels 的 online（调用线程同步语义，§5.5）。
//   // M2：执行计划缓存（形状静态时的 kernel 重排/融合机会评估）。
//   Status run_online(/* span of IBackendKernel* */);
// };

}  // namespace sharea

#endif  // SHAREA_RUNTIME_SCHEDULER_H_
