// benchmarks/bench_relu.cpp —— ReLU("fss") 微基准驱动（development-plan.md
// §6.1-8、§4.3；schema 见 benchmarks/SCHEMA.md v1.1——network 字段
// lan/wan-shaped）
//
// 代表性规模（任务书）：10^3 / 10^4 / 10^5 / 10^6 元素。
// 模式：SimChannel 本地（loopback LAN 语义）；离线/在线分开计时。
// 通信量：IChannel 计数器差值，双方合计（SCHEMA.md §4-3）。
// 精度：对拍明文 y = max(x, 0)（exact-match——DCF/Beaver 环运算精确）。
//
// 数据（固定种子 PRG）：x 为 47-bit 幅值随机符号（headroom 域内，与
// ops_test 的 PBT 同域——覆盖 x 符号 × R 半域四象限）。
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bench_framework.h"
#include "crypto/prg/prg.h"
#include "ops/relu/relu.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现链接锚（ops_test.cc 同模式）。
#include "ops/backends/fss/relu_fss.h"

using namespace sharea;
using sharea::ops::SecureReLU;
using sharea::test::sim::SimPair;

namespace {

[[maybe_unused]] const volatile bool scl_tu_anchor = [] {
  sharea::ops::backends::ReluFssBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

// 基准数据 PRG（固定种子：域 "BRL"）。
sharea::crypto::prg::Prg make_bench_prg() {
  const std::uint8_t seed[16] = {0x42, 0x52, 0x4C, 0x21, 0x00, 0x00, 0x00, 0x00,
                                 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02};
  return sharea::crypto::prg::Prg(seed).derive_child(0xBACC, 0);
}

// 单规模基准：同 bench_matmul 的计时口径（SCHEMA.md §4）。
// 进度经 stderr（stdout 只输出 schema 结果——调用方重定向 JSON/CSV 不受污染）。
bool bench_one_size(std::size_t ne, unsigned warmup, unsigned iterations,
                    sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  auto prg = make_bench_prg();
  std::fprintf(stderr, "bench_relu: n=%zu (warmup=%u iters=%u) ...\n", ne, warmup,
               iterations);

  // 固定基准数据（47-bit 幅值随机符号；全部迭代复用）。
  std::vector<std::int64_t> x(ne);
  std::vector<std::uint64_t> xu(ne), mu(ne);
  std::vector<std::uint64_t> words(ne);
  prg.fill(words.data(), ne);
  for (std::size_t i = 0; i < ne; ++i) {
    const std::uint64_t mag = words[i] >> 17;  // 47-bit
    x[i] = (words[i] & 1) ? -static_cast<std::int64_t>(mag)
                          : static_cast<std::int64_t>(mag);
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mu[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }

  std::vector<std::uint64_t> e2e_ns, online_ns, offline_ns;
  std::uint64_t online_bytes = 0;

  // SecurityLevel 从 BackendMeta 一次采集（SCHEMA.md：security_level 字段来源）。
  const char* security = nullptr;
  {
    SecureReLU probe(static_cast<std::uint32_t>(ne), "fss");
    if (probe.meta() == nullptr) {
      return false;
    }
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    std::fprintf(stderr, "bench_relu: n=%zu iter %u/%u (dealer gen + online)\n", ne,
                 iter + 1, warmup + iterations);
    // M2-6.3-9：DCF eval 并行化——每方 ThreadPool 用半数 CPU 核（两方共池
    // 时总线程 = 核数，避免过度订阅；NCS 160 核 → 每方 80 worker）。
    const std::size_t hw = std::thread::hardware_concurrency();
    const std::size_t nthreads = hw > 1 ? hw / 2 : 1;
    SimPair sim(scale, nthreads);
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mu.data(), ne);

    SecureReLU relu(static_cast<std::uint32_t>(ne), "fss");
    if (relu.meta() == nullptr) {
      return false;
    }

    // ---- 离线阶段计时（dealer 物料生成不计入，SCHEMA.md §4-4）----
    // offline 双线程并行（交互协议编排铁律——后端 offline 若为交互序，
    // 顺序单线程调用交叉死锁；批次 3 实证，与 bench_matmul 同修）。
    const auto t0 = sharea::bench::SteadyClock::now();
    {
      std::atomic<bool> ok{true};
      auto run_off = [&](sharea::PartyCtx& ctx) {
        if (relu.offline(ctx).is_err()) {
          ok.store(false);
        }
      };
      std::thread th0([&]() { run_off(sim.ctx0()); });
      std::thread th1([&]() { run_off(sim.ctx1()); });
      th0.join();
      th1.join();
      if (!ok.load()) {
        return false;
      }
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    sim.dealer_put_relu(1, ne);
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
      const std::uint64_t off_elapsed =
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
      const std::uint64_t on_elapsed =
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count());
      offline_ns.push_back(off_elapsed);
      online_ns.push_back(on_elapsed);
      e2e_ns.push_back(off_elapsed + on_elapsed);
      // 通信量：全通道计数（新 SimPair 从零计）。
      const sharea::bench::ChannelCounters d =
          sharea::bench::channel_delta(sim.channel0(), sim.channel1(),
                                    sharea::bench::ChannelCounters{});
      online_bytes = d.sent;
    }

    // 正确性对拍（每迭代都验）。
    if (y0.empty() || y1.empty() || y0[0].size() != ne) {
      return false;
    }
    for (std::size_t i = 0; i < ne; ++i) {
      const std::int64_t expect = x[i] > 0 ? x[i] : 0;
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::uint64_t got = y0[0][i] + y1[0][i];
      if (got != static_cast<std::uint64_t>(expect)) {
        return false;
      }
    }
  }

  rec->op = "relu";
  rec->backend = "fss";
  rec->shape_str = "n=" + std::to_string(ne);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(e2e_ns);
  rec->online_ns = sharea::bench::median_of(online_ns);
  rec->offline_ns = sharea::bench::median_of(offline_ns);
  rec->online_bytes = online_bytes;
  rec->offline_bytes = 0;  // M1 dealer 模式（SCHEMA.md §4-4）
  rec->security_level = security;
  rec->accuracy_kind = "exact-match";
  rec->max_abs_err = 0;
  rec->match_rate = 1.0;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const char* host = (argc > 1) ? argv[1] : "unknown-host";
  // 输出格式（argv[2]）：json | csv | both（同 bench_matmul）。
  const char* fmt = (argc > 2) ? argv[2] : "both";
  // 网络设定（argv[3]，SCHEMA.md v1.1）：lan | wan-shaped（同 bench_matmul）。
  const char* network = (argc > 3) ? argv[3] : "lan";
  sharea::bench::set_host(host);
  sharea::bench::set_network(network);

  // 迭代策略（如实入记录 iterations 字段）：小规模 5 次；10^5/10^6 的 dealer
  // 物料生成（每元素 2 份 DCF key，M1 参考实现逐 key GGM 64 层）成本高——
  // 规模越大迭代越少（中位数统计口径的迭代下限 2；预热 1 保持）。
  struct SizeSpec {
    std::size_t ne;
    unsigned iterations;
  };
  const SizeSpec sizes[] = {{1000, 5}, {10000, 5}, {100000, 2}, {1000000, 2}};

  std::vector<sharea::bench::BenchRecord> records;
  for (const SizeSpec& spec : sizes) {
    sharea::bench::BenchRecord rec;
    if (!bench_one_size(spec.ne, /*warmup=*/1, spec.iterations, &rec)) {
      std::fprintf(stderr, "bench_relu: FAIL at n=%zu\n", spec.ne);
      return 1;
    }
    records.push_back(std::move(rec));
  }

  if (std::string(fmt) != "csv") {
    std::fputs(sharea::bench::results_json("micro", records).c_str(), stdout);
  }
  if (std::string(fmt) != "json") {
    std::fputs(sharea::bench::results_csv(records).c_str(), stdout);
  }
  return 0;
}
