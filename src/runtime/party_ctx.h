// runtime/party_ctx.h —— PartyCtx：kernel 两阶段调用的运行时上下文
// （development-plan.md §5.3 机制一 offline(PartyCtx&, MaterialPool&) 的
// PartyCtx 落地；任务 M1-6.1-7 接口类型补全）
//
// ============ 布局决策（任务书"接口类型补全"） ============
// registry/backend.h 前置声明 PartyCtx 且 registry 零上层依赖（check-deps
// 规则 5），实类型定义在 runtime 层：PartyCtx 持有 Party&（角色/channel/
// party_id）与 MaterialPool&——两者都是 runtime 类型，PartyCtx 是"kernel 调用
// 的运行时句柄聚合"，归属 runtime（§5.2 职责宪章）。MaterialPool 同时以
// 独立参数出现在 offline 签名（主文档 §5.3 机制一冻结 offline(PartyCtx&,
// MaterialPool&)）；online 签名只有 PartyCtx——故 PartyCtx 聚合一份 pool 引用
// （调用方组装约定：与 offline 的 pool 参数同一实例）。
//
// 依赖方向（§5.1-1）：runtime -> registry/crypto(prg 基础件)/utils；本头
// include runtime/party.h 与 runtime/material.h（同层）。Share 经 IBackendKernel
// 返回值出现——registry 前置声明覆盖（runtime 禁 include share，check-deps
// 规则 4）。
#ifndef SHAREA_RUNTIME_PARTY_CTX_H_
#define SHAREA_RUNTIME_PARTY_CTX_H_

#include "runtime/material.h"
#include "runtime/party.h"

namespace sharea {

// PartyCtx：IBackendKernel::offline/online 的运行时上下文。
//
// - party：本方（角色/channel/party_id——channel 是协议收发的唯一出口）；
// - pool：物料池（本方私有——两方各一池；物料的双方一致性由 offline 阶段
//   保证（M1：sim/部署侧 dealer 生成对称份额分别入两池，见 tests/sim/sim.h））；
// - scale：定点小数位 s（公开协议参数，默认 14，主文档 §2.1；构造点显式传——
//   P2：s 是协议语义关键参数）。
class PartyCtx {
 public:
  PartyCtx(Party& party, MaterialPool& pool, unsigned scale) noexcept
      : m_party(&party), m_pool(&pool), m_scale(scale) {}

  PartyCtx(const PartyCtx&) noexcept = default;
  PartyCtx& operator=(const PartyCtx&) noexcept = default;
  ~PartyCtx() = default;

  Party& party() const noexcept { return *m_party; }
  IChannel& channel() const noexcept { return m_party->channel(); }
  MaterialPool& pool() const noexcept { return *m_pool; }
  std::uint32_t party_id() const noexcept { return m_party->party_id(); }
  bool is_server() const noexcept { return m_party->role() == Role::kServer; }
  unsigned scale() const noexcept { return m_scale; }

 private:
  Party* m_party;
  MaterialPool* m_pool;
  unsigned m_scale;
};

}  // namespace sharea

#endif  // SHAREA_RUNTIME_PARTY_CTX_H_
