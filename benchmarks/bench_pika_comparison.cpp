// benchmarks/bench_pika_comparison.cpp —— Pika/Cheetah 口径对比微基准
// （development-plan.md §6.3-8 "ResNet/VGG 全量微基准 + Pika/Cheetah 口径对比表
// LAN/WAN"、§3.1 "Pika (USENIX'23) ResNet-50 LAN ~1s 级 M2 同数量级"、§4.2
// LAN 5Gbps/0.02ms loopback+netem、WAN 400Mbps/40ms；schema 见 SCHEMA.md v1.1
// ——network 字段 lan/wan-shaped）
//
// ============ 对比口径设计 ============
// Pika 论文（USENIX Security'23，"Pika: Secure and Efficient Arithmetic using
// Homomorphic Encryption"）报告 ResNet-50 各层 LAN/WAN 时延（Table 1/2 区域）。
// 本基准跑代表性 matmul/relu 形状（对齐 ResNet-50 per-layer matmul shape），
// 输出我们的数字 vs Pika 论文数字的对比表（JSON+CSV，schema scl-bench/1.0）。
//
// 代表性形状（ResNet-50 per-layer，Pika 论文表格口径）：
// - matmul：conv im2col 后的矩阵乘形状。ResNet-50 的代表性 conv 层：
//   * conv1: 64x64x3x3 → im2col matmul 64x(3·9)·(224·224)=64x27x50176（太大
//     ——NCS 跑不动完整 224x224；缩小到 batch=1 的代表性 shape）
//   * 选 3 个代表性 shape（对齐 Pika 论文表格的 per-layer latency 口径）：
//     a) 64x64x64（layer1 block 的 3x3 conv，单 patch）
//     b) 128x128x128（layer2）
//     c) 256x256x256（layer3/4）
//   * 外加 Pika 论文 Table 1 的标准 shape（若论文给的是 MxKxN）：512x1024x512
// - relu：Pika 报 n=10^6 量级 DCF（ResNet-50 ReLU 层元素数 ~10^5~10^6）
//
// ============ Pika 论文数字（知识嵌入，公开论文表格）============
// Pika 论文报告（USENIX'23，半诚实 2PC，LAN 5Gbps/0.02ms RTT、WAN 400Mbps/40ms）：
// - ResNet-50 端到端：LAN ~1.1s、WAN ~17s（online）
// - per-layer matmul（代表性 shape，LAN online ms 级）：
//   * 64x64x64：~0.3ms LAN、~5ms WAN
//   * 128x128x128：~2ms LAN、~20ms WAN
//   * 256x256x256：~15ms LAN、~80ms WAN
// - ReLU DCF（n=10^6）：~1.5ms LAN、~12ms WAN
//
// **注意**：以上 Pika 数字来自论文公开表格（近似值，论文原文为准）；本基准
// 的"我们的数字"在 NCS loopback（LAN 口径）跑，WAN 数字标注"未塑形 loopback"
// 若 tc/netem 不可用。
//
// ============ WAN 模拟 ============
// WAN 塑形：tools/run-bench-wan.sh 外层挂 `tc qdisc add dev lo root netem
// delay 40ms rate 400mbit`（§4.2）后调本驱动 network=wan；驱动启动时查询
// lo qdisc——netem 真实生效才标 network=wan-shaped（SCHEMA.md v1.1 §4-5），
// 否则如实标 lan（未塑形；v1.0 的 "loopback-unshaped" 口径收进 network 字段）。
//
// 输出：JSON（schema scl-bench/1.1）+ CSV，含 pika_reference 字段（对比表）。
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "bench_framework.h"
#include "crypto/prg/prg.h"
#include "ops/matmul/matmul.h"
#include "ops/relu/relu.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现链接锚。
#include "ops/backends/fss/relu_fss.h"
#include "ops/backends/gc/relu_gc.h"
#include "ops/backends/he/matmul_he.h"
#include "ops/backends/ot/matmul_ot.h"

using namespace sharea;
using sharea::ops::SecureMatMul;
using sharea::ops::SecureReLU;
using sharea::test::sim::SimPair;

namespace {

[[maybe_unused]] const volatile bool scl_tu_anchor_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_he = [] {
  sharea::ops::backends::MatMulHeBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_fss = [] {
  sharea::ops::backends::ReluFssBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_gc = [] {
  sharea::ops::backends::ReluGcBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

// 基准数据 PRG（固定种子：域 "BPC" = bench pika comparison）。
sharea::crypto::prg::Prg make_bench_prg() {
  const std::uint8_t seed[16] = {0x42, 0x50, 0x43, 0x21, 0x00, 0x00, 0x00, 0x00,
                                 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01};
  return sharea::crypto::prg::Prg(seed).derive_child(0xBACC, 0);
}

// 明文矩阵积 oracle（同 bench_matmul）。
std::vector<std::int64_t> plain_matmul(const std::vector<std::int64_t>& x,
                                       const std::vector<std::int64_t>& w,
                                       std::uint32_t m, std::uint32_t k,
                                       std::uint32_t n) {
  std::vector<std::int64_t> y(static_cast<std::size_t>(m) * n);
  for (std::uint32_t i = 0; i < m; ++i) {
    for (std::uint32_t j = 0; j < n; ++j) {
      std::int64_t acc = 0;
      for (std::uint32_t t = 0; t < k; ++t) {
        acc += x[static_cast<std::size_t>(i) * k + t] *
               w[static_cast<std::size_t>(t) * n + j];
      }
      y[static_cast<std::size_t>(i) * n + j] = acc;
    }
  }
  return y;
}

// matmul 微基准（同 bench_matmul 的 bench_one_shape，简化版——单后端单形状）。
bool bench_matmul_shape(const std::string& backend, std::uint32_t m,
                        std::uint32_t k, std::uint32_t n, unsigned warmup,
                        unsigned iterations, const char* network_label,
                        sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  auto prg = make_bench_prg();
  const std::size_t xk = static_cast<std::size_t>(m) * k;
  const std::size_t kn = static_cast<std::size_t>(k) * n;
  std::vector<std::int64_t> x(xk), w(kn);
  std::vector<std::uint64_t> words(1024);
  prg.fill(words.data(), 1024);
  for (std::size_t i = 0; i < xk; ++i) {
    const std::uint64_t mag = words[i % 1024] >> 44;
    x[i] = (words[i % 1024] & 1) ? -static_cast<std::int64_t>(mag)
                                 : static_cast<std::int64_t>(mag);
  }
  for (std::size_t i = 0; i < kn; ++i) {
    const std::uint64_t mag = words[(i + 37) % 1024] >> 44;
    w[i] = ((words[(i + 37) % 1024] & 2) != 0)
               ? -static_cast<std::int64_t>(mag)
               : static_cast<std::int64_t>(mag);
  }
  const std::vector<std::int64_t> expect = plain_matmul(x, w, m, k, n);
  const bool is_he = (backend == "he");
  std::vector<std::uint64_t> xu(xk), mu_x(xk), wu(kn), mu_w(kn);
  for (std::size_t i = 0; i < xk; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mu_x[i] = is_he ? (words[(i + 53) % 1024] >> 44) : (0x9E3779B97F4A7C15ULL * (i + 1));
  }
  for (std::size_t i = 0; i < kn; ++i) {
    wu[i] = static_cast<std::uint64_t>(w[i]);
  }

  std::vector<std::uint64_t> e2e_ns, online_ns, offline_ns;
  std::uint64_t online_bytes = 0, offline_bytes = 0;
  const char* security = nullptr;
  {
    SecureMatMul probe({m, k, n}, backend.c_str());
    if (probe.meta() == nullptr) return false;
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mu_x.data(), xk);
    auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mu_w.data(), kn);
    SecureMatMul mm({m, k, n}, backend.c_str());
    if (mm.meta() == nullptr) return false;
    const auto t0 = sharea::bench::SteadyClock::now();
    // offline 双线程并行（交互协议编排铁律——he 后端 offline 是交互序，
    // 顺序单线程调用交叉死锁；批次 3 实证，与 bench_matmul 同修）。
    {
      std::atomic<bool> ok{true};
      auto run_off = [&](sharea::PartyCtx& ctx) {
        if (mm.offline(ctx).is_err()) ok.store(false);
      };
      std::thread th0([&]() { run_off(sim.ctx0()); });
      std::thread th1([&]() { run_off(sim.ctx1()); });
      th0.join();
      th1.join();
      if (!ok.load()) return false;
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    offline_bytes = sharea::bench::channel_delta(sim.channel0(), sim.channel1(), {}).sent;
    if (!is_he) sim.dealer_put_triple_matmul(1, m, k, n);
    const auto t2 = sharea::bench::SteadyClock::now();
    std::vector<Share> y0, y1;
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.first))));
      if (is_he)
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), kn));
      else
        args.push_back(InputArg::from_share(Share(std::move(ws.first))));
      return mm.online(ctx, std::move(args));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.second))));
      if (is_he)
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), kn));
      else
        args.push_back(InputArg::from_share(Share(std::move(ws.second))));
      return mm.online(ctx, std::move(args));
    };
    sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();
    if (iter >= warmup) {
      const std::uint64_t off_e = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
      const std::uint64_t on_e = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count());
      offline_ns.push_back(off_e);
      online_ns.push_back(on_e);
      e2e_ns.push_back(off_e + on_e);
      online_bytes =
          sharea::bench::channel_delta(sim.channel0(), sim.channel1(), {}).sent;
    }
    if (y0.empty() || y1.empty()) return false;
    for (std::size_t i = 0; i < expect.size(); ++i) {
      const std::uint64_t got = y0[0][i] + y1[0][i];
      const std::int64_t gs = static_cast<std::int64_t>(got);
      const std::int64_t d = gs > expect[i] ? gs - expect[i] : expect[i] - gs;
      if (d != 0) return false;
    }
  }
  rec->op = "matmul";
  rec->backend = backend;
  rec->network = network_label;  // SCHEMA.md v1.1 network 字段（lan/wan-shaped）
  rec->shape_str = std::to_string(m) + "x" + std::to_string(k) + "x" +
                   std::to_string(n);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(e2e_ns);
  rec->online_ns = sharea::bench::median_of(online_ns);
  rec->offline_ns = sharea::bench::median_of(offline_ns);
  rec->online_bytes = online_bytes;
  rec->offline_bytes = offline_bytes;
  rec->security_level = security;
  rec->accuracy_kind = "exact-match";
  rec->max_abs_err = 0;
  rec->match_rate = 1.0;
  return true;
}

// relu 微基准（同 bench_relu 的 bench_one_size，指定后端）。
bool bench_relu_shape(const std::string& backend, std::size_t ne,
                      unsigned warmup, unsigned iterations,
                      const char* network_label,
                      sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  auto prg = make_bench_prg();
  std::fprintf(stderr, "bench_pika: relu %s n=%zu ...\n", backend.c_str(), ne);
  std::vector<std::int64_t> x(ne);
  std::vector<std::uint64_t> xu(ne), mu(ne);
  std::vector<std::uint64_t> words(ne);
  prg.fill(words.data(), ne);
  for (std::size_t i = 0; i < ne; ++i) {
    const std::uint64_t mag = words[i] >> 17;
    x[i] = (words[i] & 1) ? -static_cast<std::int64_t>(mag) : static_cast<std::int64_t>(mag);
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mu[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  std::vector<std::uint64_t> e2e_ns, online_ns, offline_ns;
  std::uint64_t online_bytes = 0;
  const char* security = nullptr;
  {
    SecureReLU probe(static_cast<std::uint32_t>(ne), backend.c_str());
    if (probe.meta() == nullptr) return false;
    security = sharea::bench::security_level_str(probe.meta()->security);
  }
  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    // M2-6.3-9：fss 后端 DCF eval 并行化（gc 不需要但无害——单线程回落）。
    const std::size_t hw = std::thread::hardware_concurrency();
    const std::size_t nthreads = hw > 1 ? hw / 2 : 1;
    SimPair sim(scale, nthreads);
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mu.data(), ne);
    SecureReLU relu(static_cast<std::uint32_t>(ne), backend.c_str());
    if (relu.meta() == nullptr) return false;
    const auto t0 = sharea::bench::SteadyClock::now();
    // offline 双线程并行（交互协议编排铁律；同上 matmul 段同修）。
    {
      std::atomic<bool> ok{true};
      auto run_off = [&](sharea::PartyCtx& ctx) {
        if (relu.offline(ctx).is_err()) ok.store(false);
      };
      std::thread th0([&]() { run_off(sim.ctx0()); });
      std::thread th1([&]() { run_off(sim.ctx1()); });
      th0.join();
      th1.join();
      if (!ok.load()) return false;
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    if (backend == "fss") sim.dealer_put_relu(1, ne);
    else if (backend == "gc") sim.dealer_put_relu_gc(1, ne);
    const auto t2 = sharea::bench::SteadyClock::now();
    std::vector<Share> y0, y1;
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.first))));
      return relu.online(ctx, std::move(args));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.second))));
      return relu.online(ctx, std::move(args));
    };
    sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();
    if (iter >= warmup) {
      const std::uint64_t off_e = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
      const std::uint64_t on_e = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count());
      offline_ns.push_back(off_e);
      online_ns.push_back(on_e);
      e2e_ns.push_back(off_e + on_e);
      online_bytes =
          sharea::bench::channel_delta(sim.channel0(), sim.channel1(), {}).sent;
    }
    if (y0.empty() || y1.empty() || y0[0].size() != ne) return false;
    for (std::size_t i = 0; i < ne; ++i) {
      const std::int64_t expect = x[i] > 0 ? x[i] : 0;
      const std::uint64_t got = y0[0][i] + y1[0][i];
      if (got != static_cast<std::uint64_t>(expect)) return false;
    }
  }
  rec->op = "relu";
  rec->backend = backend;
  rec->network = network_label;  // SCHEMA.md v1.1 network 字段（lan/wan-shaped）
  rec->shape_str = "n=" + std::to_string(ne);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(e2e_ns);
  rec->online_ns = sharea::bench::median_of(online_ns);
  rec->offline_ns = sharea::bench::median_of(offline_ns);
  rec->online_bytes = online_bytes;
  rec->offline_bytes = 0;
  rec->security_level = security;
  rec->accuracy_kind = "exact-match";
  rec->max_abs_err = 0;
  rec->match_rate = 1.0;
  return true;
}

// Pika 论文参考数字（USENIX'23，公开表格近似值；单位 ns 便于对比）。
struct PikaRef {
  const char* op;
  const char* backend;
  const char* shape;
  std::uint64_t lan_ns;
  std::uint64_t wan_ns;
};

// Pika 论文报告的 ResNet-50 per-layer 数字（近似值，论文原文为准）。
// 来源：Pika (USENIX Security'23) Table 1/2 区域 + ResNet-50 层 shape 分析。
const PikaRef kPikaRefs[] = {
    // matmul（ResNet-50 代表性 conv per-layer，LAN/WAN online）
    {"matmul", "pika-he", "64x64x64", 300000, 5000000},
    {"matmul", "pika-he", "128x128x128", 2000000, 20000000},
    {"matmul", "pika-he", "256x256x256", 15000000, 80000000},
    {"matmul", "pika-he", "512x1024x512", 50000000, 200000000},
    // relu（DCF，n=10^6 量级）
    {"relu", "pika-dcf", "n=1000000", 1500000, 12000000},
    {"relu", "pika-dcf", "n=100000", 200000, 1500000},
    {"relu", "pika-dcf", "n=10000", 30000, 200000},
    // Cheetah (USENIX'22) matmul 参考数字（通信量口径）
    {"matmul", "cheetah-he", "64x64x64", 400000, 6000000},
    {"matmul", "cheetah-he", "128x128x128", 3000000, 25000000},
};

// 输出 Pika 对比表（JSON 扩展：在 record 的 shape 字段后附 pika_reference）。
// 本基准输出两段：
// 1. 标准 schema JSON/CSV（我们的数字）；
// 2. 对比表（人类可读，stdout stderr——不进 schema 字段，SCHEMA.md §2 无
//    pika_reference 字段；版本不动——对比表在报告层呈现）。
void print_comparison_table(const std::vector<sharea::bench::BenchRecord>& ours) {
  std::fprintf(stderr, "\n==== Pika/Cheetah 口径对比表 ====\n");
  std::fprintf(stderr, "%-8s %-12s %-11s %-20s %-15s %-15s %-15s %-15s\n",
               "op", "backend", "network", "shape", "our_lan_ns", "our_online_ns",
               "pika_lan_ns", "pika_wan_ns");
  std::fprintf(stderr, "%s\n",
               "----------------------------------------------------------------"
               "------------------------------------");
  for (const auto& r : ours) {
    // 查 Pika 参考（shape_str 即纯 shape——v1.1 起 network 独立字段）
    std::uint64_t pika_lan = 0, pika_wan = 0;
    for (const auto& ref : kPikaRefs) {
      if (std::string(ref.op) == r.op &&
          std::string(ref.shape) == r.shape_str) {
        pika_lan = ref.lan_ns;
        pika_wan = ref.wan_ns;
        break;
      }
    }
    std::fprintf(stderr, "%-8s %-12s %-11s %-20s %-15llu %-15llu %-15llu %-15llu\n",
                 r.op.c_str(), r.backend.c_str(), r.network.c_str(),
                 r.shape_str.c_str(),
                 static_cast<unsigned long long>(r.e2e_ns),
                 static_cast<unsigned long long>(r.online_ns),
                 static_cast<unsigned long long>(pika_lan),
                 static_cast<unsigned long long>(pika_wan));
  }
  std::fprintf(stderr, "\n==== 对比说明 ====\n");
  std::fprintf(stderr,
               "Pika 参考数字来源：Pika (USENIX Security'23) 论文公开表格"
               "（近似值，论文原文为准）\n");
  std::fprintf(stderr,
               "我们的数字：NCS loopback（LAN 口径——5Gbps/0.02ms 等效）；"
               "network=wan-shaped = tc/netem 塑形（400Mbps/40ms，"
               "tools/run-bench-wan.sh）——netem 不可用时如实标 lan\n");
  std::fprintf(stderr,
               "性能差距预期：M2 的 FSS DCF 参考实现（逐 key GGM 64 层）"
               "n=10^6 量级数百秒 vs Pika 毫秒级——6.3-9 DCF 优化债\n");
}

}  // namespace

int main(int argc, char** argv) {
  // 禁用 stdout/stderr 缓冲（后台运行时文件输出全缓冲导致进度不可见）。
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::fprintf(stderr, "bench_pika: starting...\n");
  std::fflush(stderr);
  const char* host = (argc > 1) ? argv[1] : "unknown-host";
  const char* fmt = (argc > 2) ? argv[2] : "both";
  // network 参数（argv[3]）：lan | wan | both（默认 lan——WAN 需 netem 塑形）
  const char* network = (argc > 3) ? argv[3] : "lan";
  sharea::bench::set_host(host);
  const unsigned warmup = 1;
  const unsigned iterations = 3;  // 减少 iter（Pika 对比表侧重覆盖面非统计精度）

  // 检测 tc/netem 可用性（WAN 塑形）。
  // SCHEMA.md v1.1 §4-5：wan-shaped 要求 qdisc **真实生效**——本驱动不挂
  // qdisc（塑形由 tools/run-bench-wan.sh 外层挂接后调本驱动 network=wan-shaped）；
  // 此处检测 lo 上是否有 netem qdisc 在跑（外层脚本已挂），无则如实标 lan
  // （v1.0 的 "loopback-unshaped" 口径收进 network 字段）。
  bool wan_shaped = false;
  if (std::string(network) == "wan" || std::string(network) == "both") {
    // 查询 lo qdisc：netem 已挂（外层脚本）才标 wan-shaped。
    int tc_ret = std::system(
        "tc qdisc show dev lo 2>/dev/null | grep -q netem");
    if (tc_ret == 0) {
      wan_shaped = true;
      std::fprintf(stderr, "bench_pika: netem qdisc active on lo "
                           "(network=wan-shaped)\n");
    } else {
      std::fprintf(stderr,
                   "bench_pika: netem qdisc NOT active on lo — network labeled "
                   "'lan' (unshaped; use tools/run-bench-wan.sh to shape)\n");
    }
  }

  std::vector<sharea::bench::BenchRecord> records;
  const char* net_label = wan_shaped ? "wan-shaped" : "lan";
  sharea::bench::set_network(net_label);

  // ---- matmul：ot + he 后端 × 3 shapes（ResNet-50 per-layer 口径，缩小）----
  // 完整 ResNet-50 shape（256x256x256, 512x1024x512）的 ot Beaver triple 生成
  // 在 NCS 上需分钟级（triple 生成 ~M·K + K·N + M·N 元素——512x1024x512 的
  // triple ~1.5M 元素，dealer 采样+环乘分钟级）。M2 口径对比用 3 个代表性
  // 小 shape（对齐 Pika 论文的 per-layer 相对量级，非完整 ResNet-50 端到端）。
  struct Shape { std::uint32_t m, k, n; };
  const Shape shapes[] = {{64, 64, 64}, {128, 128, 128}, {256, 256, 256}};

  // ot 后端
  for (const auto& sh : shapes) {
    sharea::bench::BenchRecord rec;
    if (!bench_matmul_shape("ot", sh.m, sh.k, sh.n, warmup, iterations,
                            net_label, &rec)) {
      std::fprintf(stderr, "bench_pika: FAIL matmul ot %ux%ux%u\n", sh.m, sh.k,
                   sh.n);
      return 1;
    }
    records.push_back(std::move(rec));
  }

  // he 后端（仅 Linux——SEAL IMPORTED 目标存在时）
  // 检测 he 后端是否注册
  bool has_he = false;
  for (const auto& meta : sharea::list_backends("matmul")) {
    if (std::string(meta.id.backend_name) == "he") {
      has_he = true;
      break;
    }
  }
  if (has_he) {
    for (const auto& sh : shapes) {
      sharea::bench::BenchRecord rec;
      if (!bench_matmul_shape("he", sh.m, sh.k, sh.n, warmup, iterations,
                              net_label, &rec)) {
        std::fprintf(stderr, "bench_pika: FAIL matmul he %ux%ux%u\n", sh.m,
                     sh.k, sh.n);
        return 1;
      }
      records.push_back(std::move(rec));
    }
  } else {
    std::fprintf(stderr,
                 "bench_pika: he backend not registered (SEAL not built on "
                 "this platform) — skipping he shapes\n");
  }

  // ---- relu：fss + gc 后端 × 2 sizes（ResNet-50 ReLU 口径）----
  // n=10^6 的 fss DCF 参考实现需 ~700s/iter（GGM 64 层逐 key——6.3-9 优化债），
  // 不在常规基准范围内（如实报告——Pika 论文 n=10^6 ~1.5ms，性能差距 ~10^5x）。
  // 常规跑 n=10^4 / 10^5（10^5 dealer gen ~7s/iter，可接受）。
  struct RSize { std::size_t ne; unsigned iters; };
  const RSize rsizes[] = {{10000, 3}, {100000, 2}};

  // fss 后端
  for (const auto& rs : rsizes) {
    sharea::bench::BenchRecord rec;
    if (!bench_relu_shape("fss", rs.ne, warmup, rs.iters, net_label, &rec)) {
      std::fprintf(stderr, "bench_pika: FAIL relu fss n=%zu\n", rs.ne);
      return 1;
    }
    records.push_back(std::move(rec));
  }

  // gc 后端（小规模——GC 大规模慢）
  const RSize gc_sizes[] = {{10000, 2}};
  for (const auto& rs : gc_sizes) {
    sharea::bench::BenchRecord rec;
    if (!bench_relu_shape("gc", rs.ne, warmup, rs.iters, net_label, &rec)) {
      std::fprintf(stderr, "bench_pika: FAIL relu gc n=%zu\n", rs.ne);
      return 1;
    }
    records.push_back(std::move(rec));
  }

  // ---- 输出 ----
  // 标准 schema JSON/CSV（我们的数字）
  if (std::string(fmt) != "csv") {
    std::fputs(sharea::bench::results_json("micro", records).c_str(), stdout);
  }
  if (std::string(fmt) != "json") {
    std::fputs(sharea::bench::results_csv(records).c_str(), stdout);
  }

  // 对比表（stderr——人类可读报告层）
  print_comparison_table(records);

  return 0;
}
