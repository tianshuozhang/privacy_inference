// benchmarks/bench_matmul.cpp —— MatMul("ot") 微基准驱动（development-plan.md
// §6.1-8、§4.3；schema 见 benchmarks/SCHEMA.md v1.0 冻结）
//
// 代表性形状（任务书）：64×64×64、128×128×128、512×1024×512。
// 模式：SimChannel 本地（loopback LAN 语义，§4.2——NCS loopback 是 LAN 基准
// 的合法口径；WAN/netem M2）。离线/在线分开计时（SCHEMA.md §4-2）。
// 通信量：跑前基线 → 跑后差值，双方合计（SCHEMA.md §4-3；IChannel 计数器
// 唯一来源，主文档 §5.5）。
// 精度：对拍明文 int64 矩阵积（数据域设计无环绕——exact-match 口径）。
//
// 数据（固定种子 PRG，离线可复现）：x/W 定点 s=14 域内小幅值随机（每元素
// 20-bit 幅值 × 随机符号：512·1024·512 的 k 项积 < 2^20·2^20·2^10 = 2^50
// ——headroom 域内，明文 int64 oracle 无环绕）。
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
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
#include "ops/backends/ot/matmul_ot.h"

using namespace scl;
using scl::ops::SecureMatMul;
using scl::test::sim::SimPair;

namespace {

// 静态库 TU 拉入锚（注册表自注册对象所在 TU 无引用符号会被链接器丢弃）。
[[maybe_unused]] const volatile bool scl_tu_anchor = [] {
  scl::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == scl::SecurityLevel::kSemiHonest;
}();

// 基准数据 PRG（固定种子：域 "BMM"——离线可复现）。
scl::crypto::prg::Prg make_bench_prg() {
  const std::uint8_t seed[16] = {0x42, 0x4D, 0x4D, 0x21, 0x00, 0x00, 0x00, 0x00,
                                 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01};
  return scl::crypto::prg::Prg(seed).derive_child(0xBACC, 0);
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

// 单形状基准：预热 warmup 次后计 iterations 次（每次独立 SimPair + 物料，
// dealer 生成不计入时延——SCHEMA.md §4-4）。
bool bench_one_shape(std::uint32_t m, std::uint32_t k, std::uint32_t n,
                     unsigned warmup, unsigned iterations, scl::bench::BenchRecord* rec,
                     std::uint64_t* max_abs_err_out) {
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

  // 明文 → 环表示 + 份额拆分（mask 固定）。
  std::vector<std::uint64_t> xu(xk), mu_x(xk), wu(kn), mu_w(kn);
  for (std::size_t i = 0; i < xk; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mu_x[i] = 0x9E3779B97F4A7C15ULL * (i + 1);
  }
  prg.fill(mu_w.data(), kn);
  for (std::size_t i = 0; i < kn; ++i) {
    wu[i] = static_cast<std::uint64_t>(w[i]);
  }

  std::vector<std::uint64_t> e2e_ns, online_ns, offline_ns;
  std::uint64_t online_bytes = 0;

  // SecurityLevel 从 BackendMeta 一次采集（SCHEMA.md：security_level 字段来源）。
  const char* security = nullptr;
  {
    SecureMatMul probe({m, k, n}, "ot");
    if (probe.meta() == nullptr) {
      return false;
    }
    security = scl::bench::security_level_str(probe.meta()->security);
  }

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    auto xs = scl::split_secret<Z64, Plain>(xu.data(), mu_x.data(), xk);
    auto ws = scl::split_secret<Z64, Plain>(wu.data(), mu_w.data(), kn);

    SecureMatMul mm({m, k, n}, "ot");
    if (mm.meta() == nullptr) {
      return false;
    }

    // ---- 离线阶段计时：kernel.offline（dealer 物料生成不计入，SCHEMA.md §4-4）----
    const auto t0 = scl::bench::SteadyClock::now();
    if (mm.offline(sim.ctx0()).is_err() || mm.offline(sim.ctx1()).is_err()) {
      return false;
    }
    const auto t1 = scl::bench::SteadyClock::now();
    // dealer 物料（生成不计入任何时延段——M1 dealer 模式，SCHEMA.md §4-4；
    // 后端 offline 是池预检延迟语义，入池顺序不影响协议正确性）。
    sim.dealer_put_triple_matmul(1, m, k, n);
    const auto t2 = scl::bench::SteadyClock::now();

    const scl::bench::ChannelCounters base =
        scl::bench::ChannelCounters{};  // 计数从零（新 SimPair）

    std::vector<Share> y0, y1;
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.first))));
      args.push_back(InputArg::from_share(Share(std::move(ws.first))));
      return mm.online(ctx, std::move(args));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.second))));
      args.push_back(InputArg::from_share(Share(std::move(ws.second))));
      return mm.online(ctx, std::move(args));
    };

    scl::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = scl::bench::SteadyClock::now();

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
      const scl::bench::ChannelCounters d =
          scl::bench::channel_delta(sim.channel0(), sim.channel1(), base);
      online_bytes = d.sent;
    }

    // 正确性对拍（每迭代都验——基准数据必须正确，否则时延数字无意义）。
    if (y0.empty() || y1.empty()) {
      return false;
    }
    std::uint64_t max_err = 0;
    for (std::size_t i = 0; i < expect.size(); ++i) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::uint64_t got = y0[0][i] + y1[0][i];
      const std::int64_t got_signed = static_cast<std::int64_t>(got);
      const std::int64_t diff =
          got_signed > expect[i] ? got_signed - expect[i] : expect[i] - got_signed;
      if (static_cast<std::uint64_t>(diff) > max_err) {
        max_err = static_cast<std::uint64_t>(diff);
      }
    }
    *max_abs_err_out = max_err;
    if (max_err != 0) {
      return false;  // 数据域设计内应 exact-match
    }
  }

  rec->op = "matmul";
  rec->backend = "ot";
  rec->shape_str = std::to_string(m) + "x" + std::to_string(k) + "x" +
                    std::to_string(n);
  rec->iterations = iterations;
  rec->e2e_ns = scl::bench::median_of(e2e_ns);
  rec->online_ns = scl::bench::median_of(online_ns);
  rec->offline_ns = scl::bench::median_of(offline_ns);
  rec->online_bytes = online_bytes;  // 单次在线通信量（每迭代相同协议，取最后迭代）
  rec->offline_bytes = 0;            // M1 dealer 模式：离线不经信道（SCHEMA.md §4-4）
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
  scl::bench::set_host(host);
  const unsigned warmup = 1;
  const unsigned iterations = 5;

  std::vector<scl::bench::BenchRecord> records;
  const struct { std::uint32_t m, k, n; } shapes[] = {
      {64, 64, 64}, {128, 128, 128}, {512, 1024, 512}};
  for (const auto& sh : shapes) {
    scl::bench::BenchRecord rec;
    std::uint64_t max_err = 0;
    if (!bench_one_shape(sh.m, sh.k, sh.n, warmup, iterations, &rec, &max_err)) {
      std::fprintf(stderr, "bench_matmul: FAIL at shape %ux%ux%u\n", sh.m, sh.k,
                   sh.n);
      return 1;
    }
    records.push_back(std::move(rec));
  }

  if (std::string(fmt) != "csv") {
    std::fputs(scl::bench::results_json("micro", records).c_str(), stdout);
  }
  if (std::string(fmt) != "json") {
    std::fputs(scl::bench::results_csv(records).c_str(), stdout);
  }
  return 0;
}
