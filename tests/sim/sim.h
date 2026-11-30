// tests/sim/sim.h —— 最小两方协议仿真器（development-plan.md §4.4 第二层"协议仿真"、
// §6.1-7 任务书"sim/ 下先建最小仿真器"）
//
// ============ 形态决策（任务书：单线程顺序交替 vs 双线程） ============
// 本仿真器采用**双线程**形态（与 tests/share_test.cc 的既有截断仿真同一模式）：
// 两方各一线程经 SimChannel 互通——理由：
// 1. share_test 已建立该模式（一致性、模板可复用）；
// 2. 双线程 + 阻塞 SimChannel 强制协议的**通信序真实化**（非对称通信序的
//    死锁会被真实暴露——单线程交替执行会掩盖）；
// 3. std::thread 允许出现在 tests/（check-threads.sh 只扫 src/crypto、src/ops）。
// 任务书设想的"party0.step → party1.step 单线程交替"是双线程的特例（协议
// 自身的 send/recv 序即交替驱动），无需专门单线程驱动器。
//
// 基础设施（M1）：
// - SimPair：SimChannel 对 + 双 Party（各 1-worker ThreadPool）+ 双 MaterialPool
//   + 固定种子 dealer Prg（dealer：make_triple_* 的两半分别入两方池——
//   "双方一致物料的 dealer 编排"归 sim/部署层，后端只从 pool acquire）；
// - run_pair(fn0, fn1)：双线程执行两方协议体（任一方失败 -> abort 带诊断，
//   消息含公开元数据，§4.8 打印安全）。
// 种子策略：固定种子（可复现，§4.3 测试专用随机；真实部署的 dealer 种子
// 经网络/TEE 协商，M2+）。
#ifndef SCL_TESTS_SIM_SIM_H_
#define SCL_TESTS_SIM_SIM_H_

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <utility>

#include "crypto/prg/prg.h"
#include "ops/backends/fss/material_gen.h"
#include "ops/backends/ot/material_gen.h"
#include "runtime/channel.h"
#include "runtime/material.h"
#include "runtime/party.h"
#include "runtime/party_ctx.h"
#include "share/triple.h"
#include "utils/result.h"

namespace scl::test::sim {

// 固定测试种子 dealer Prg（可复现；域 "DEAL"）。
inline scl::crypto::prg::Prg make_dealer_prg() {
  const std::uint8_t seed[16] = {0x53, 0x49, 0x4D, 0x53, 0x49, 0x4D, 0x53, 0x49,
                                 0x4D, 0x00, 0x00, 0x00, 0x51, 0x41, 0x4C, 0x21};
  return scl::crypto::prg::Prg(seed).derive_child(0x51A17, 0);
}

// 两方仿真环境（channel 对 + 双 Party + 双 pool + dealer）。
class SimPair {
 public:
  explicit SimPair(unsigned scale)
      : m_ch(scl::make_sim_channel_pair()),
        m_tp0(std::make_unique<ThreadPool>(1)),
        m_tp1(std::make_unique<ThreadPool>(1)),
        m_p0(std::make_unique<Party>(Role::kServer, *m_ch.first, *m_tp0, 0)),
        m_p1(std::make_unique<Party>(Role::kClient, *m_ch.second, *m_tp1, 1)),
        m_ctx0(PartyCtx(*m_p0, m_mat0, scale)),
        m_ctx1(PartyCtx(*m_p1, m_mat1, scale)),
        m_dealer(make_dealer_prg()) {}

  SimPair(const SimPair&) = delete;
  SimPair& operator=(const SimPair&) = delete;

  PartyCtx& ctx0() noexcept { return m_ctx0; }  // server (party_id 0)
  PartyCtx& ctx1() noexcept { return m_ctx1; }  // client (party_id 1)
  MaterialPool& mat0() noexcept { return m_mat0; }
  MaterialPool& mat1() noexcept { return m_mat1; }

  // dealer：count 份逐元素 triple 入两方池（生成器：ops/backends/ot/material_gen）。
  void dealer_put_triples(std::size_t count, std::size_t n) {
    for (std::size_t c = 0; c < count; ++c) {
      auto pair = scl::ops::backends::make_triple_pair(m_dealer, n);
      pair.first.type = scl::share::triple_material_type();
      pair.second.type = scl::share::triple_material_type();
      m_mat0.put(std::move(pair.first));
      m_mat1.put(std::move(pair.second));
    }
  }

  // dealer：count 份矩阵 triple 入两方池。
  void dealer_put_triple_matmul(std::size_t count, std::uint32_t m, std::uint32_t k,
                                std::uint32_t n) {
    for (std::size_t c = 0; c < count; ++c) {
      auto pair = scl::ops::backends::make_triple_matmul(m_dealer, m, k, n);
      pair.first.type = scl::share::triple_material_type();
      pair.second.type = scl::share::triple_material_type();
      m_mat0.put(std::move(pair.first));
      m_mat1.put(std::move(pair.second));
    }
  }

  // dealer：count 份 ReLU 关联物料入两方池（生成器：ops/backends/fss/material_gen）。
  void dealer_put_relu(std::size_t count, std::size_t n) {
    for (std::size_t c = 0; c < count; ++c) {
      auto pair = scl::ops::backends::make_relu_material_pair(m_dealer, n);
      pair.first.type = scl::share::triple_material_type();
      pair.second.type = scl::share::triple_material_type();
      m_mat0.put(std::move(pair.first));
      m_mat1.put(std::move(pair.second));
    }
  }

 private:
  std::pair<std::unique_ptr<SimChannel>, std::unique_ptr<SimChannel>> m_ch;
  std::unique_ptr<ThreadPool> m_tp0;
  std::unique_ptr<ThreadPool> m_tp1;
  std::unique_ptr<Party> m_p0;
  std::unique_ptr<Party> m_p1;
  MaterialPool m_mat0;
  MaterialPool m_mat1;
  PartyCtx m_ctx0;
  PartyCtx m_ctx1;
  scl::crypto::prg::Prg m_dealer;
};

// 双线程执行两方 Status 协议体（任一方失败 -> abort 带诊断）。
// Fn 签名：Status(PartyCtx&)。
template <typename Fn0, typename Fn1>
void run_pair(PartyCtx& ctx0, PartyCtx& ctx1, Fn0&& fn0, Fn1&& fn1) {
  std::thread t0([&]() {
    Status s = fn0(ctx0);
    if (s.is_err()) {
      std::fprintf(stderr, "sim: party0 failed: %s\n", s.error().msg.c_str());
      std::abort();
    }
  });
  std::thread t1([&]() {
    Status s = fn1(ctx1);
    if (s.is_err()) {
      std::fprintf(stderr, "sim: party1 failed: %s\n", s.error().msg.c_str());
      std::abort();
    }
  });
  t0.join();
  t1.join();
}

// 双线程执行有值协议体（两方返回值 move 收集；T move-assignable）。
// Fn 签名：Result<T>(PartyCtx&)。
template <typename T, typename Fn0, typename Fn1>
void run_pair_collect(T* out0, T* out1, PartyCtx& ctx0, PartyCtx& ctx1, Fn0&& fn0,
                      Fn1&& fn1) {
  std::thread t0([&]() {
    auto r = fn0(ctx0);
    if (r.is_err()) {
      std::fprintf(stderr, "sim: party0 failed: %s\n", r.error().msg.c_str());
      std::abort();
    }
    *out0 = std::move(r.value());
  });
  std::thread t1([&]() {
    auto r = fn1(ctx1);
    if (r.is_err()) {
      std::fprintf(stderr, "sim: party1 failed: %s\n", r.error().msg.c_str());
      std::abort();
    }
    *out1 = std::move(r.value());
  });
  t0.join();
  t1.join();
}

}  // namespace scl::test::sim

#endif  // SCL_TESTS_SIM_SIM_H_
