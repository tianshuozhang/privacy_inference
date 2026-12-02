// ops/verify_session.h —— kernel 级恶意安全验证会话预留（M3 直通实现）
// （development-plan.md §6.4-7、§7.3 "工程落地路径"）
//
// ============ 设计依据（§7.3 原文约束） ============
// M2/M3：为每个 kernel 预留 **VerifySession 协议对象**（交互式验证阶段，
// 默认实现为直通/零开销）——注意 malicious 校验是**两方交互协议**（交换
// MAC 开口、一致性挑战），不是单方输出上的本地钩子，故必须以协议对象形式
// 预留而非回调钩子。
//
// 本头是 M3 的直通实现（默认实现零开销）：
// - begin_online/finish_online 全部返回 ok、零通信、零计算；
// - M4 恶意档（§7.2）将特化 AuthLevel=Mac/Zk 后在此会话对象上实现
//   两方交互校验（MAC 开口/一致性挑战）——kernel 的调用位点不变。
//
// 接入契约（每个 ops/backends/<proto>/ kernel 后端）：
//   class XxxBackend final : public IBackendKernel {
//     sharea::ops::VerifySession m_verify;          // 成员
//   ...
//   online() 开头：Status vb = m_verify.begin_online(ctx); 错误透传；
//          结尾：Status vf = m_verify.finish_online(ctx); 错误透传；
//   （直通版本无任何行为变化——纯调用位点预留，M4 校验语义注入点。）
//
// 依赖方向（§5.1）：ops 层 include registry/utils（PartyCtx 前置声明——
// runtime 头不引入，本头零上层依赖零 crypto；调用方 TU 已含 party_ctx.h）。
#ifndef SHAREA_OPS_VERIFY_SESSION_H_
#define SHAREA_OPS_VERIFY_SESSION_H_

#include "utils/result.h"

namespace sharea {

class PartyCtx;  // 前置声明（runtime/party_ctx.h；调用方 TU 已可见）

namespace ops {

// VerifySession：kernel 在线阶段的验证会话（M3 直通；M4 交互校验注入点）。
//
// 线程契约：一个 kernel 实例属一方的一个调用线程——会话对象随实例，
// 无跨线程共享。
// 直通语义（M3）：active() == false、begin/finish 零开销返回 ok。
class VerifySession {
 public:
  VerifySession() noexcept = default;
  ~VerifySession() = default;
  VerifySession(const VerifySession&) noexcept = default;
  VerifySession& operator=(const VerifySession&) noexcept = default;
  VerifySession(VerifySession&&) noexcept = default;
  VerifySession& operator=(VerifySession&&) noexcept = default;

  // online() 入口钩位（M4：两方 MAC 开口/一致性挑战的启动；M3 直通）。
  [[nodiscard]] Status begin_online(PartyCtx& /*ctx*/) noexcept {
    return Status::ok();
  }

  // online() 出口钩位（M4：链尾统一挑战的会话登记/校验收口；M3 直通）。
  [[nodiscard]] Status finish_online(PartyCtx& /*ctx*/) noexcept {
    return Status::ok();
  }

  // 会话是否启用校验（M3 恒 false——调度器/基准可据此标注 SemiHonest 档）。
  bool active() const noexcept { return false; }
};

}  // namespace ops

}  // namespace sharea

#endif  // SHAREA_OPS_VERIFY_SESSION_H_
