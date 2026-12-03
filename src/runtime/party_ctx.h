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

#include <cstdlib>

#include "runtime/channel.h"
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
//
// ============ 3PC 第二通道（双通道扩展，债务 B 任务 1） ============
// 3PC 环形拓扑需要每方两条通道（发右 P_{i+1} + 发左 P_{i+2}——环上两个对端）。
// **侵入最小方案选择**：PartyCtx 增加可选第二通道 channel2（nullptr 默认），
// 而非独立 PartyCtx3 子结构——理由：
//   a) Party 引用语义不变（2PC 用例零改动——channel2 缺省 nullptr，
//      has_channel2() == false 时所有既有代码路径逐字节不变）；
//   b) 子结构方案 PartyCtx3 需要新类型穿透 IBackendKernel::offline/online
//      签名（registry 接口冻结——主文档 §5.3 机制一），或 dynamic_cast 分叉
//      （rtti 开销 + 违反"无 RTTI"倾向）；可选成员是零签名改动；
//   c) 第二通道归属语义与第一通道一致（生命周期归调用方——Party 只持引用
//      的既有纪律直接沿用，channel2 同样非所有）。
// 3PC 编排约定：P_i 的 channel() = 到 P_{i+1 mod 3}、channel2() = 到
// P_{i+2 mod 3}（share/rss.h rss_beaver_mul 头注的三方帧序表）。
class PartyCtx {
 public:
  PartyCtx(Party& party, MaterialPool& pool, unsigned scale) noexcept
      : m_party(&party), m_pool(&pool), m_scale(scale) {}

  // 3PC 双通道构造：channel2 是第二通道（到 P_{i+2 mod 3} 的对端连接）；
  // 生命周期归调用方（与第一通道同纪律——PartyCtx 均非所有）。
  // 2PC 用例不传 channel2（nullptr——has_channel2() == false）。
  PartyCtx(Party& party, MaterialPool& pool, unsigned scale,
          IChannel& channel2) noexcept
      : m_party(&party), m_pool(&pool), m_scale(scale), m_channel2(&channel2) {}

  PartyCtx(const PartyCtx&) noexcept = default;
  PartyCtx& operator=(const PartyCtx&) noexcept = default;
  ~PartyCtx() = default;

  Party& party() const noexcept { return *m_party; }
  IChannel& channel() const noexcept { return m_party->channel(); }
  MaterialPool& pool() const noexcept { return *m_pool; }
  std::uint32_t party_id() const noexcept { return m_party->party_id(); }
  bool is_server() const noexcept { return m_party->role() == Role::kServer; }
  unsigned scale() const noexcept { return m_scale; }

  // ---- 第二通道（3PC 环形拓扑；2PC 用例不可用）----
  // has_channel2() == false 时（2PC 缺省构造）调用 channel2() 是编程错误
  // （3PC 协议代码必须先判 has_channel2）——直接 abort（coding-standard
  // §5.1 panic 白名单：前置条件违约属编程错误非运行时错误）。
  bool has_channel2() const noexcept { return m_channel2 != nullptr; }
  IChannel& channel2() const noexcept {
    if (m_channel2 == nullptr) {
      std::abort();
    }
    return *m_channel2;
  }

 private:
  Party* m_party;
  MaterialPool* m_pool;
  unsigned m_scale;
  IChannel* m_channel2 = nullptr;  // 3PC 第二通道（非所有；2PC nullptr）
};

}  // namespace sharea

#endif  // SHAREA_RUNTIME_PARTY_CTX_H_
