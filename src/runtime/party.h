// runtime/party.h —— 参与方角色与 Party 组装（development-plan.md §5.5 接口契约、
// §6.1-4；coding-standard.md §6.1 唯一线程池）
//
// 职责宪章（§5.2）：runtime 负责角色、通信、物料池、两阶段调度——不做密码学。
//
// Role：Client/Server（2PC 主轴）+ Helper（M4 3PC 预留，主文档 §2.1）。
//
// Party：角色 + channel 引用 + 线程池句柄 + party_id。
// - channel 不归 Party 所有（channel 生命周期归调用方：仿真器/部署代码构造，
//   Party 只持引用——两/三方共享进程的 sim 场景与独立进程的 net 场景统一）；
// - 线程池同样不归 Party 所有（多 Party 共进程共享一个池是 sim 场景常态；
//   池生命周期归调用方）；
// - make_party(Role, IChannel&, threads=16)：工厂（主文档 §5.5 冻结签名）；
//   threads 参数经调用方预先构造的 ThreadPool 传入——工厂签名按主文档
//   "threads=16" 参数字面量落地时与"Party 不持有池"冲突（池归调用方则
//   工厂无从传 threads），落地决策：make_party 提供两个重载：
//     a) make_party(role, channel, ThreadPool&)：共享池（sim 多方共池）；
//     b) make_party(role, channel, threads)：独占池（threads 构造新池，
//        归 Party 独有——单方部署场景便捷入口；party 持 unique_ptr）。
//   主签名的 threads 参数由 b 覆盖（默认 16 与主文档一致）。
#ifndef SHAREA_RUNTIME_PARTY_H_
#define SHAREA_RUNTIME_PARTY_H_

#include <cstddef>
#include <cstdint>
#include <memory>

#include "runtime/channel.h"
#include "runtime/thread_pool.h"

namespace sharea {

// 参与方角色（development-plan.md §2.1：client-server 2PC 主轴；
// Helper 为 M4 3PC 档预留）。
enum class Role : std::uint8_t {
  kClient,  // 持输入
  kServer,  // 持权重
  kHelper,  // [M4] 3PC 第三方（RSS/ replicated secret sharing）
};

// Party：协议参与方运行时句柄（角色 + 通信 + 线程池 + id）。
class Party {
 public:
  // 共享池构造：channel 与 pool 生命周期归调用方（sim 多方共池常态）。
  Party(Role role, IChannel& channel, ThreadPool& shared_pool,
        std::uint32_t party_id);

  // 独占池构造：threads 个 worker 的新池归本 Party 所有。
  Party(Role role, IChannel& channel, std::size_t threads, std::uint32_t party_id);

  ~Party() = default;
  Party(const Party&) = delete;
  Party& operator=(const Party&) = delete;
  Party(Party&&) = default;
  Party& operator=(Party&&) = default;

  Role role() const noexcept { return m_role; }
  IChannel& channel() const noexcept { return *m_channel; }
  ThreadPool& pool() noexcept { return *m_pool; }
  const ThreadPool& pool() const noexcept { return *m_pool; }
  std::uint32_t party_id() const noexcept { return m_party_id; }

 private:
  Role m_role;
  IChannel* m_channel;                       // 非所有（调用方持有）
  ThreadPool* m_pool;                        // 所有权见 m_owned_pool
  std::unique_ptr<ThreadPool> m_owned_pool;  // 独占构造时非空
  std::uint32_t m_party_id;
};

// 工厂（主文档 §5.5：make_party(Role, IChannel&, threads=16)）：
// 独占池版本——threads 默认 16（主文档默认值）。
std::unique_ptr<Party> make_party(Role role, IChannel& channel,
                                  std::size_t threads = 16);

// 共享池版本（sim 多方共进程场景：多 Party 共用一个池）。
std::unique_ptr<Party> make_party(Role role, IChannel& channel,
                                  ThreadPool& shared_pool);

}  // namespace sharea

#endif  // SHAREA_RUNTIME_PARTY_H_
