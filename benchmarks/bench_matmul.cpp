// benchmarks/bench_matmul.cpp —— MatMul 微基准驱动（development-plan.md
// §6.1-8、§6.3-3 HE 后端、§4.3；schema 见 benchmarks/SCHEMA.md v1.1
// ——network 字段 lan/wan-shaped）
//
// 代表性形状（任务书）：64×64×64、128×128×128、512×1024×512。
// 后端：经注册表 list_backends("matmul") 自动遍历（M2-6.3-3：ot + he）。
// 模式：SimChannel 本地（loopback LAN 语义，§4.2——NCS loopback 是 LAN 基准
// 的合法口径；WAN/netem M2）。离线/在线分开计时（SCHEMA.md §4-2）。
// 通信量：跑前基线 → 跑后差值，双方合计（SCHEMA.md §4-3；IChannel 计数器
// 唯一来源，主文档 §5.5）。
// 精度：对拍明文 int64 矩阵积（数据域设计无环绕——exact-match 口径）。
//
// 后端差异适配（遍历框架内的后端分支）：
// - ot：x/W 双 kShare 份额（dealer triple 物料）；
// - he：W server kLocalPlain（he 后端契约：kShare W 不支持）；x 份额
//   有界 mask 拆分（he 值域契约 |份额| < 2^20——数据域 20-bit 幅值随机
//   符号 + 20-bit mask，份额 < 2^21 域内）。
//
// 数据（固定种子 PRG，离线可复现）：x/W 定点 s=14 域内小幅值随机（每元素
// 20-bit 幅值 × 随机符号：512·1024·512 的 k 项积 < 2^20·2^20·2^10 = 2^50
// ——headroom 域内，明文 int64 oracle 无环绕）。
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bench_framework.h"
#include "crypto/prg/prg.h"
#include "ops/matmul/matmul.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现链接锚（ops_test.cc 同模式：静态库自注册 TU 拉入）。
#include "ops/backends/he/matmul_he.h"
#include "ops/backends/ot/matmul_ot.h"

using namespace sharea;
using sharea::ops::SecureMatMul;
using sharea::test::sim::SimPair;

namespace {

// 静态库 TU 拉入锚（注册表自注册对象所在 TU 无引用符号会被链接器丢弃）。
[[maybe_unused]] const volatile bool scl_tu_anchor_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_he = [] {
  sharea::ops::backends::MatMulHeBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

// 基准数据 PRG（固定种子：域 "BMM"——离线可复现）。
sharea::crypto::prg::Prg make_bench_prg() {
  const std::uint8_t seed[16] = {0x42, 0x4D, 0x4D, 0x21, 0x00, 0x00, 0x00, 0x00,
                                 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01};
  return sharea::crypto::prg::Prg(seed).derive_child(0xBACC, 0);
}

// 明文矩阵积 oracle（int64 累加；数据域设计 |Σ| < 2^62，无环绕——exact-match）。
std::vector<std::int64_t> plain_matmul(const std::vector<std::int64_t>& x,
                                       const std::vector<std::int64_t>& w,
                                       std::uint32_t m, std::uint32_t k, std::uint32_t n) {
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

// 单形状×单后端基准：预热 warmup 次后计 iterations 次（每次独立 SimPair +
// 物料，dealer 生成不计入时延——SCHEMA.md §4-4）。
bool bench_one_shape(const std::string& backend, std::uint32_t m, std::uint32_t k,
                     std::uint32_t n, unsigned warmup, unsigned iterations,
                     sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  auto prg = make_bench_prg();

  // 固定基准数据（x/W：20-bit 幅值随机符号；同一数据全部迭代复用——测时延
  // 非随机性）。
  const std::size_t xk = static_cast<std::size_t>(m) * k;
  const std::size_t kn = static_cast<std::size_t>(k) * n;
  std::vector<std::int64_t> x(xk), w(kn);
  std::vector<std::uint64_t> words(1024);
  prg.fill(words.data(), 1024);
  for (std::size_t i = 0; i < xk; ++i) {
    const std::uint64_t mag = words[i % 1024] >> 44;  // 20-bit
    x[i] = (words[i % 1024] & 1) ? -static_cast<std::int64_t>(mag)
                                 : static_cast<std::int64_t>(mag);
  }
  for (std::size_t i = 0; i < kn; ++i) {
    const std::uint64_t mag = words[(i + 37) % 1024] >> 44;
    w[i] = ((words[(i + 37) % 1024] & 2) != 0) ? -static_cast<std::int64_t>(mag)
                                               : static_cast<std::int64_t>(mag);
  }
  const std::vector<std::int64_t> expect = plain_matmul(x, w, m, k, n);

  const bool is_he = (backend == "he");
  // 明文 → 环表示 + 份额拆分（mask 固定；he 后端：x 份额 mask 有界 20-bit
  // ——he 值域契约（|份额| < 2^20：|x| < 2^20 + |mask| < 2^20 ⟹ 份额 < 2^21，
  // 域内））。
  std::vector<std::uint64_t> xu(xk), mu_x(xk), wu(kn), mu_w(kn);
  for (std::size_t i = 0; i < xk; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    if (is_he) {
      mu_x[i] = words[(i + 53) % 1024] >> 44;  // 20-bit 有界 mask
    } else {
      mu_x[i] = 0x9E3779B97F4A7C15ULL * (i + 1);
    }
  }
  prg.fill(mu_w.data(), kn);
  for (std::size_t i = 0; i < kn; ++i) {
    wu[i] = static_cast<std::uint64_t>(w[i]);
  }

  std::vector<std::uint64_t> e2e_ns, online_ns, offline_ns;
  std::uint64_t online_bytes = 0;
  std::uint64_t offline_bytes = 0;

  // SecurityLevel 从 BackendMeta 一次采集（SCHEMA.md：security_level 字段来源）。
  const char* security = nullptr;
  {
    SecureMatMul probe({m, k, n}, backend.c_str());
    if (probe.meta() == nullptr) {
      return false;
    }
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mu_x.data(), xk);
    // ot：W 双方份额；he：W server LocalPlain（后端契约）——wu 直接复用
    // （明文 K×N 的环表示 = 原值 uint64 cast）。
    auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mu_w.data(), kn);

    SecureMatMul mm({m, k, n}, backend.c_str());
    if (mm.meta() == nullptr) {
      return false;
    }

    // ---- 离线阶段计时：kernel.offline（dealer 物料生成不计入，SCHEMA.md §4-4）----
    // offline 双线程并行（交互协议编排铁律：matmul-he 的 offline 是交互序
    // ——client 发 pk/seed、server 收；顺序单线程调用交叉死锁，批次 3 实证）。
    const auto t0 = sharea::bench::SteadyClock::now();
    {
      std::atomic<bool> ok{true};
      auto run_off = [&](sharea::PartyCtx& ctx) {
        if (mm.offline(ctx).is_err()) {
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
    const std::uint64_t off_online_bytes =
        sharea::bench::channel_delta(sim.channel0(), sim.channel1(), {}).sent;
    offline_bytes = off_online_bytes;  // 离线阶段线上通信（he：公钥+种子；ot：0）
    // dealer 物料（生成不计入任何时延段——M1 dealer 模式，SCHEMA.md §4-4；
    // 后端 offline 是池预检延迟语义，入池顺序不影响协议正确性）。
    if (!is_he) {
      sim.dealer_put_triple_matmul(1, m, k, n);
    }
    const auto t2 = sharea::bench::SteadyClock::now();

    const sharea::bench::ChannelCounters base =
        sharea::bench::ChannelCounters{};  // 计数从零（新 SimPair）

    std::vector<Share> y0, y1;
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.first))));
      if (is_he) {
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), kn));
      } else {
        args.push_back(InputArg::from_share(Share(std::move(ws.first))));
      }
      return mm.online(ctx, std::move(args));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.second))));
      if (is_he) {
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), kn));
      } else {
        args.push_back(InputArg::from_share(Share(std::move(ws.second))));
      }
      return mm.online(ctx, std::move(args));
    };

    sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();

    if (iter >= warmup) {
      // offline = t1-t0（dealer 段剔除）；online = t3-t2；e2e = 两者合计。
      const std::uint64_t off_elapsed =
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
      const std::uint64_t on_elapsed =
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count());
      offline_ns.push_back(off_elapsed);
      online_ns.push_back(on_elapsed);
      e2e_ns.push_back(off_elapsed + on_elapsed);
      const sharea::bench::ChannelCounters d =
          sharea::bench::channel_delta(sim.channel0(), sim.channel1(), base);
      online_bytes = d.sent;
    }

    // 正确性对拍（每迭代都验——基准数据必须正确，否则时延数字无意义）。
    if (y0.empty() || y1.empty()) {
      return false;
    }
    for (std::size_t i = 0; i < expect.size(); ++i) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::uint64_t got = y0[0][i] + y1[0][i];
      const std::int64_t got_signed = static_cast<std::int64_t>(got);
      const std::int64_t diff =
          got_signed > expect[i] ? got_signed - expect[i] : expect[i] - got_signed;
      if (diff != 0) {
        return false;  // 数据域设计内应 exact-match
      }
    }
  }

  rec->op = "matmul";
  rec->backend = backend;
  rec->shape_str = std::to_string(m) + "x" + std::to_string(k) + "x" +
                    std::to_string(n);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(e2e_ns);
  rec->online_ns = sharea::bench::median_of(online_ns);
  rec->offline_ns = sharea::bench::median_of(offline_ns);
  rec->online_bytes = online_bytes;  // 单次在线通信量（每迭代相同协议，取最后迭代）
  rec->offline_bytes = offline_bytes;  // 离线阶段线上字节（he：公钥+种子）
  rec->security_level = security;
  rec->accuracy_kind = "exact-match";
  rec->max_abs_err = 0;
  rec->match_rate = 1.0;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const char* host = (argc > 1) ? argv[1] : "unknown-host";
  // 输出格式（argv[2]）：json | csv | both（默认 both——单流双段；分开落盘时
  // 用 json/csv 各跑一次或流分割）。
  const char* fmt = (argc > 2) ? argv[2] : "both";
  // 网络设定（argv[3]，SCHEMA.md v1.1）：lan | wan-shaped（默认 lan；wan-shaped
  // 要求 tc/netem qdisc 已由 tools/run-bench-wan.sh 外层挂接——本驱动不挂 qdisc，
  // 调用方如实标注）。
  const char* network = (argc > 3) ? argv[3] : "lan";
  sharea::bench::set_host(host);
  sharea::bench::set_network(network);
  const unsigned warmup = 1;
  const unsigned iterations = 5;

  // 后端自动遍历（注册表 list_backends("matmul")——M2-6.3-3 he 接入后
  // 自动含 ot + he；新后端注册即入基准，无需改本驱动）。
  std::vector<std::string> backends;
  for (const auto& meta : sharea::list_backends("matmul")) {
    backends.push_back(meta.id.backend_name);
  }
  if (backends.empty()) {
    std::fprintf(stderr, "bench_matmul: no matmul backends registered\n");
    return 1;
  }

  std::vector<sharea::bench::BenchRecord> records;
  const struct { std::uint32_t m, k, n; } shapes[] = {
      {64, 64, 64}, {128, 128, 128}, {512, 1024, 512}};
  for (const auto& b : backends) {
    for (const auto& sh : shapes) {
      sharea::bench::BenchRecord rec;
      if (!bench_one_shape(b, sh.m, sh.k, sh.n, warmup, iterations, &rec)) {
        std::fprintf(stderr, "bench_matmul: FAIL at backend %s shape %ux%ux%u\n",
                     b.c_str(), sh.m, sh.k, sh.n);
        return 1;
      }
      records.push_back(std::move(rec));
    }
  }

  if (std::string(fmt) != "csv") {
    std::fputs(sharea::bench::results_json("micro", records).c_str(), stdout);
  }
  if (std::string(fmt) != "json") {
    std::fputs(sharea::bench::results_csv(records).c_str(), stdout);
  }
  return 0;
}
