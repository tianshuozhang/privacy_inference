// runtime/scheduler.h —— M4-6.5-7 SecurityLevel 过滤 + 全局一致性框架
// （development-plan.md §6.5-7/§7.3）
//
// ============ 职责（M4 落地面） ============
// 1. **SecurityLevel 过滤**（§5.3 机制一前置强制）：组装 kernel 链时
//    拒绝 SecurityLevel 低于管线安全档的后端混入（防 semi-honest 后端
//    静默混入恶意管线——安全归因失真）；
// 2. **全局一致性挑战（链尾收口）**：§7.3——恶意方在多个 kernel 间
//    使用不一致份额是 malicious 2PC 的真正工作量；调度器收集整条
//    kernel 链的验证会话（VerifySession 登记），统一在链尾执行一致性
//    挑战（M4 本版：check_mac 链尾聚合接口——挑战广播 + 各链
//    数据/MAC 开口的一轮收口）。
//
// M1-M3 的 kernel 直调模式（offline/online 直接调用）不受影响——
// Scheduler 是**链编排的可选层**（§5.5 调用方可选直接调 kernel）。
#ifndef SHAREA_RUNTIME_SCHEDULER_H_
#define SHAREA_RUNTIME_SCHEDULER_H_

#include <cstdint>
#include <vector>

#include "registry/backend.h"
#include "utils/result.h"

namespace sharea {

class IBackendKernel;

// ---- SecurityLevel 过滤（§6.5-7 第一项）----
// 管线安全档 required：链中任一 kernel 的 security 声明低于 required
// 则拒绝（档序 SemiHonest < Covert < MaliciousAbort < Malicious——
// registry 枚举序即比较基）。
// 返回 ok / err kInvalidArgument（消息含公开档名——公开元数据 §4.8）。
Status check_chain_security(const std::vector<const IBackendKernel*>& kernels,
                             SecurityLevel required);

// ---- 全局一致性挑战（§6.5-7 第二项；链尾收口）----
// 恶意方跨 kernel 不一致份额的检出锚（fusion 输入侧 MAC 链对账）：
// 挑战 r 公开派生（双方独立计算一致——零通信）；链尾对聚合份额执行
// share/mac.h check_mac（数据段+MAC 段开口校验）。
class GlobalConsistencyChallenge {
 public:
  // 链尾挑战 r 公开派生（链长+总元素数公开元数据 → r 双方一致）。
  static std::uint64_t derive_challenge(std::size_t chain_len,
                                         std::size_t total_elems);

  // 聚合校验编排位（fusion 链示例 tests/m4_chain_test.cc 演示：
  // 收集各 kernel 输出（认证份额——数据段+MAC 段）→ r 派生 →
  // check_mac 双方执行）。本类静态工具；编排语义在测试/示例层。
};

}  // namespace sharea

#endif  // SHAREA_RUNTIME_SCHEDULER_H_
