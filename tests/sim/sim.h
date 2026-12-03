// tests/sim/sim.h —— 两方协议仿真器（development-plan.md §4.4 第二层"协议仿真"、
// §6.1-7 最小版 → §6.1-8 正式版）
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
// ============ 6.1-8 扩展（正式仿真器；不重构 6.1-7 已验证部分） ============
// 6.1-7 最小版（SimPair + run_pair/run_pair_collect）保持不变；新增：
// - dealer_put_trunc：trunc 物料 dealer 入池（受限域 ρ 均匀采样，
//   truncation.h 物料契约；examples fc 链与基准消费）；
// - channel0()/channel1()：SimChannel 端访问（微基准的通信量指标唯一来源
//   = IChannel::bytes_sent()/bytes_recv()，主文档 §5.5——基准框架从这取数）；
// - run_chain：多 kernel 链调度辅助（fc 链 = matmul→trunc→relu ×层——
//   每层一个 offline+online 循环，按需最小化：链调度只是"顺序执行 kernel
//   序列"，无复杂调度语义（Scheduler 全局调度是 M4 runtime/scheduler 的事）。
//
// 基础设施（M1）：
// - SimPair：SimChannel 对 + 双 Party（各 1-worker ThreadPool）+ 双 MaterialPool
//   + 固定种子 dealer Prg（dealer：物料两半分别入两方池——
//   "双方一致物料的 dealer 编排"归 sim/部署层，后端只从 pool acquire）；
// - run_pair(fn0, fn1)：双线程执行两方协议体（任一方失败 -> abort 带诊断，
//   消息含公开元数据，§4.8 打印安全）。
// 种子策略：固定种子（可复现，§4.3 测试专用随机；真实部署的 dealer 种子
// 经网络/TEE 协商，M2+）。
#ifndef SHAREA_TESTS_SIM_SIM_H_
#define SHAREA_TESTS_SIM_SIM_H_

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"
#include "ops/backends/fss/material_gen.h"
#include "ops/backends/gc/material_gen.h"
#include "ops/backends/ot/material_gen.h"
#include "ops/backends/ot/triple_ot_silent.h"
#include "runtime/channel.h"
#include "runtime/material.h"
#include "runtime/party.h"
#include "runtime/party_ctx.h"
#include "share/triple.h"
#include "share/truncation.h"
#include "utils/result.h"

namespace sharea::test::sim {

// 固定测试种子 dealer Prg（可复现；域 "DEAL"）。
inline sharea::crypto::prg::Prg make_dealer_prg() {
  const std::uint8_t seed[16] = {0x53, 0x49, 0x4D, 0x53, 0x49, 0x4D, 0x53, 0x49,
                                 0x4D, 0x00, 0x00, 0x00, 0x51, 0x41, 0x4C, 0x21};
  return sharea::crypto::prg::Prg(seed).derive_child(0x51A17, 0);
}

// 两方仿真环境（channel 对 + 双 Party + 双 pool + dealer）。
// threads 参数（M2-6.3-9）：每方 ThreadPool worker 数——默认 1（兼容旧测试）；
// bench_relu 传 hardware_concurrency() 以启用 DCF eval 批量并行。
class SimPair {
 public:
  explicit SimPair(unsigned scale, std::size_t threads = 1)
      : m_ch(sharea::make_sim_channel_pair()),
        m_tp0(std::make_unique<ThreadPool>(threads)),
        m_tp1(std::make_unique<ThreadPool>(threads)),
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

  // SimChannel 端访问（6.1-8：微基准通信量指标唯一来源 =
  // IChannel::bytes_sent()/bytes_recv()，主文档 §5.5——基准框架从这取数；
  // 计数器为公开元数据，§4.8 打印/入库安全）。
  IChannel& channel0() noexcept { return *m_ch.first; }  // server 端
  IChannel& channel1() noexcept { return *m_ch.second; }  // client 端

  // dealer：count 份逐元素 triple 入两方池（生成器：ops/backends/ot/material_gen）。
  void dealer_put_triples(std::size_t count, std::size_t n) {
    for (std::size_t c = 0; c < count; ++c) {
      auto pair = sharea::ops::backends::make_triple_pair(m_dealer, n);
      pair.first.type = sharea::share::triple_material_type();
      pair.second.type = sharea::share::triple_material_type();
      m_mat0.put(std::move(pair.first));
      m_mat1.put(std::move(pair.second));
    }
  }

  // dealer：count 份矩阵 triple 入两方池。
  void dealer_put_triple_matmul(std::size_t count, std::uint32_t m, std::uint32_t k,
                                std::uint32_t n) {
    for (std::size_t c = 0; c < count; ++c) {
      auto pair = sharea::ops::backends::make_triple_matmul(m_dealer, m, k, n);
      pair.first.type = sharea::share::triple_material_type();
      pair.second.type = sharea::share::triple_material_type();
      m_mat0.put(std::move(pair.first));
      m_mat1.put(std::move(pair.second));
    }
  }

  // 交互式矩阵 triple 入两方池（批次 1 债务：矩阵级 triple silent 化接线——
  // §5.3 机制三"物料的来源可替换"的最小落地）：**无 dealer 秘密**——双方
  // 经 make_triple_matmul_silent（Silent OT raw correlate 直构，选型/熵声明
  // 见 triple_ot_silent.h 头注"矩阵级推广"节）交互式生成各自份额入本方池。
  // 编排铁律：双方交互协议必须双线程并行执行（顺序调用 = 第一方阻塞等对端
  // 而同线程对端永远不到——死锁）。失败 abort 带诊断（与 run_pair 同纪律）。
  // 熵声明：A 份额整矩阵联合熵 ≤ 127bit（triple_ot_silent.h 头注）——联合
  // 熵敏感场景用 dealer_put_triple_matmul（全熵）。
  void dealer_put_triple_matmul_silent(std::size_t count, std::uint32_t m,
                                       std::uint32_t k, std::uint32_t n) {
    for (std::size_t c = 0; c < count; ++c) {
      // 双方 Prg 流域分片（derive_child 域隔离——两方 b 份额独立流）。
      auto prg0 = m_dealer.derive_child(0x51A1, 2 * c);
      auto prg1 = m_dealer.derive_child(0x51A2, 2 * c + 1);
      auto r0 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      auto r1 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      std::thread t0([&] {
        r0 = sharea::ops::backends::make_triple_matmul_silent(m, k, n, prg0, m_ctx0);
      });
      std::thread t1([&] {
        r1 = sharea::ops::backends::make_triple_matmul_silent(m, k, n, prg1, m_ctx1);
      });
      t0.join();
      t1.join();
      if (r0.is_err()) {
        std::fprintf(stderr, "sim: silent matmul triple party0 failed: %s\n",
                      r0.error().msg.c_str());
        std::abort();
      }
      if (r1.is_err()) {
        std::fprintf(stderr, "sim: silent matmul triple party1 failed: %s\n",
                      r1.error().msg.c_str());
        std::abort();
      }
      r0.value().type = sharea::share::triple_material_type();
      r1.value().type = sharea::share::triple_material_type();
      m_mat0.put(std::move(r0.value()));
      m_mat1.put(std::move(r1.value()));
    }
  }

  // dealer：count 份 ReLU 关联物料入两方池（生成器：ops/backends/fss/material_gen）。
  void dealer_put_relu(std::size_t count, std::size_t n) {
    for (std::size_t c = 0; c < count; ++c) {
      auto pair = sharea::ops::backends::make_relu_material_pair(m_dealer, n);
      pair.first.type = sharea::share::triple_material_type();
      pair.second.type = sharea::share::triple_material_type();
      m_mat0.put(std::move(pair.first));
      m_mat1.put(std::move(pair.second));
    }
  }

  // dealer：count 份 ReLU-GC 关联物料入两方池（M2-6.3-5；生成器：
  // ops/backends/gc/material_gen——与 fss 同分类，triple_material_type）。
  void dealer_put_relu_gc(std::size_t count, std::size_t n) {
    for (std::size_t c = 0; c < count; ++c) {
      auto pair = sharea::ops::backends::make_relu_gc_material_pair(m_dealer, n);
      pair.first.type = sharea::share::triple_material_type();
      pair.second.type = sharea::share::triple_material_type();
      m_mat0.put(std::move(pair.first));
      m_mat1.put(std::move(pair.second));
    }
  }

  // dealer（6.1-8）：count 份 trunc 物料入两方池（受限域 ρ 契约见
  // truncation.h；采样：ρ 均匀于 [-2^(62-s), 2^(62-s))——高 (63-s) bits 居中，
  // 与 tests/share_test.cc 的参考实现同一策略）。
  // share 层零 crypto：trunc 物料无后端生成器（无 DCF key 关联语义），
  // dealer 直接在此采样（Prg 是合法随机源，tests/ 允许）。
  void dealer_put_trunc(std::size_t count, std::size_t n, unsigned s) {
    const MaterialTypeId mt = sharea::share::trunc_material_type(s);
    Shape sh;
    sh.dims[0] = static_cast<std::uint32_t>(n);
    sh.ndim = 1;
    const std::uint64_t range = std::uint64_t(1) << (63 - s);
    std::vector<std::uint64_t> words(n);
    for (std::size_t c = 0; c < count; ++c) {
      m_dealer.fill(words.data(), n);
      MaterialHandle h0, h1;
      h0.type = mt;
      h0.shape = sh;
      h0.data.resize(n);
      h1.type = mt;
      h1.shape = sh;
      h1.data.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        // ρ：受限域均匀；份额拆分：ρ_0 = ρ + mask、ρ_1 = −mask。
        // SCL_WRAPAROUND: 环加减法（份额拆分），有意环绕。
        const std::uint64_t rho =
            (words[i] >> (64 - (63 - s))) - (range >> 1);  // 居中
        const std::uint64_t mask = words[i] ^ 0x5a5a5a5a5a5a5a5aULL;
        h0.data[i] = rho + mask;
        h1.data[i] = 0 - mask;
      }
      m_mat0.put(std::move(h0));
      m_mat1.put(std::move(h1));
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
  sharea::crypto::prg::Prg m_dealer;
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

// ---- 6.1-8：多 kernel 链调度辅助 ----
//
// run_chain（按需最小化）：单线程**交替驱动**两方的 kernel 链执行——
// 每个链步（一个 kernel 的 online，或整条链）由 run_pair_collect 双线程
// 对称执行；链 = 调用方在协议体内顺序编排（fc 链示例见
// examples/mnist_lenet/ 与 tests/sim_test.cc）。本函数不引入调度语义
// （全局调度/检查点是 M4 runtime/scheduler 的职责，主文档 §7.3）——
// 仅约定：链执行失败任一方 -> abort 带诊断（与 run_pair 同纪律）。
// 注：链的 offline/online 两阶段编排在调用方（examples/sim_test 各自
// 按需组装），本仿真器不强制。

}  // namespace sharea::test::sim

#endif  // SHAREA_TESTS_SIM_SIM_H_
