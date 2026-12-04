// benchmarks/bench_transformer.cpp —— Transformer 算子微基准驱动
// （development-plan.md §6.4-6、§4.3 kernel 级微基准；schema 见
// benchmarks/SCHEMA.md v1.1——network 字段 lan/wan-shaped）
//
// 覆盖算子（M3-6.4-1/2/3 已交付，全部 "ot" 后端）：
//   gelu      n=768（hidden 维）
//   softmax   n=768（任务书形状——z0(n) 已按 bind 的 n 参数化定标，n=768 域内
//             达标收敛）+ n=8（旧定标口径回归行）
//   layernorm n=768
//   embedding rows=1000 x cols=768（词表规模）
//   ln_fused  M=8,K=768,N=768（matmul->LN 融合，BLB 路线；W 幅值经
//             Goldschmidt 精度带校准——行 var 落 [0.02,2.9]）
//   attention M=8,D=768,p=0（B 档批 2：单头 softmax(QK^T/√d)V 编排壳——
//             组合壳经注册表 matmul+softmax；W 幅值校准使 QK^T/√d 域内
//             （softmax Newton 收敛域 (−1,0.8)），p=0 无预缩放）
//
// 测量口径（SCHEMA.md §4 冻结，同 bench_matmul）：
//   - steady_clock；warmup=1、iterations=5、中位数；
//   - offline = kernel.offline 调用时延（dealer 物料生成不计入）；
//   - online = kernel.online 时延；e2e = 合计；
//   - 通信量：channel_delta 双方合计（IChannel 计数器唯一来源，§5.5）。
//
// 精度口径（近似算子 within-tolerance，SCHEMA.md §2）：
//   - gelu/softmax/layernorm/ln_fused：近似算子（分段多项式/Newton/
//     Goldschmidt）——max_abs_err 用定点整数单位（输出 scale 的 1 ULP 数），
//     match_rate = 容差内元素比率（容差 = 64 ULP，对齐 transformer_test
//     的 2^-6 浮点预算口径）；
//   - embedding：协议精确——exact-match（1 ULP 内定点编码往返）。
//
// 协议核：照抄 tests/transformer_test.cc 的 run_gelu/run_softmax/
// run_layernorm/run_embedding/run_ln_fused（含物料账单——实际 acquire
// 逐次数为准，后端头注记账：gelu=triple(14,ne)+trunc(1,ne,14)+
// trunc(14,ne,20)+trunc(1,ne,1)；softmax=triple(17,ne)+trunc(8,ne,14)+
// trunc(8,ne,26)+trunc(1,ne,38)；layernorm=triple(3,ne)+triple(1,31)+
// trunc(11,1,14)+trunc(2,ne,14)+trunc(11,1,28)+trunc(10,1,1)；
// embedding=rmask(rows) x1+triple_matmul(2,1,rows,cols)；ln_fused=
// triple_matmul(1,M,K,N)+triple(3M,N)+triple(M,31)+trunc(M,N,14)+
// trunc(11M,1,14)+trunc(2M,N,14)+trunc(11M,1,28)+trunc(10M,1,1)）。
//
// 数据（固定种子 Prg，域 "BTF"）：值域落各算子头注声明域——gelu |x|<6
// 取 (-5,5)；softmax (-1,0.8)；layernorm O(1)；embedding 表 O(1) 行可区分。
//
// TU 锚：5 个 transformer 后端类的 volatile lambda 锚
// （tests/transformer_test.cc 64-89 行模式）。
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "bench_framework.h"
#include "crypto/prg/prg.h"
#include "ops/transformer/attention.h"
#include "ops/transformer/embedding.h"
#include "ops/transformer/gelu.h"
#include "ops/transformer/layernorm.h"
#include "ops/transformer/ln_fused.h"
#include "ops/transformer/softmax.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现链接锚（SCL_REGISTER_BACKEND 所在 TU 的链接锚）。
#include "ops/backends/ot/embedding_ot.h"
#include "ops/backends/ot/gelu_ot.h"
#include "ops/backends/ot/layernorm_ot.h"
#include "ops/backends/ot/ln_fused_ot.h"
#include "ops/backends/ot/matmul_ot.h"
#include "ops/backends/ot/softmax_ot.h"

using namespace sharea;
using sharea::ops::SecureAttention;
using sharea::ops::SecureEmbedding;
using sharea::ops::SecureGELU;
using sharea::ops::SecureLayerNorm;
using sharea::ops::SecureLayerNormFused;
using sharea::ops::SecureSoftmax;
using sharea::test::sim::SimPair;

namespace {

// ---- TU 拉入锚（tests/transformer_test.cc 64-89 行模式）----
[[maybe_unused]] const volatile bool scl_tu_anchor_gelu_ot = [] {
  sharea::ops::backends::GeluOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_softmax_ot = [] {
  sharea::ops::backends::SoftmaxOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_layernorm_ot = [] {
  sharea::ops::backends::LayerNormOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_embedding_ot = [] {
  sharea::ops::backends::EmbeddingOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_ln_fused_ot = [] {
  sharea::ops::backends::LayerNormFusedOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_matmul_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

// 基准数据 PRG（固定种子：域 "BTF"——离线可复现）。
sharea::crypto::prg::Prg make_bench_prg() {
  const std::uint8_t seed[16] = {0x42, 0x54, 0x46, 0x21, 0x00, 0x00, 0x00, 0x00,
                                 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06};
  return sharea::crypto::prg::Prg(seed).derive_child(0xBACC, 0);
}

// 补码符号解释（环值 -> 有符号；transformer_test 同式）。
std::int64_t to_signed(std::uint64_t g) {
  if (g >= (std::uint64_t(1) << 63)) {
    return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
  }
  return static_cast<std::int64_t>(g);
}

// ---- 明文 oracle ----

// GELU oracle：G(x) = 0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))。
double gelu_ref(double x) {
  const double kSqrt2Pi = 0.7978845608028654;
  const double kC3 = 0.044715;
  const double u = kSqrt2Pi * (x + kC3 * x * x * x);
  return 0.5 * x * (1.0 + std::tanh(u));
}

std::vector<double> softmax_ref(const std::vector<double>& x) {
  double sum = 0.0;
  for (double v : x) {
    sum += std::exp(v);
  }
  std::vector<double> z(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    z[i] = std::exp(x[i]) / sum;
  }
  return z;
}

std::vector<double> layernorm_ref(const std::vector<double>& x,
                                  const std::vector<double>& gamma,
                                  const std::vector<double>& beta) {
  const std::size_t n = x.size();
  double mu = 0.0;
  for (double v : x) {
    mu += v;
  }
  mu /= static_cast<double>(n);
  double var = 0.0;
  for (double v : x) {
    var += (v - mu) * (v - mu);
  }
  var /= static_cast<double>(n);
  const double inv_sigma = 1.0 / std::sqrt(var);
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    y[i] = (x[i] - mu) * inv_sigma * gamma[i] + beta[i];
  }
  return y;
}

// 逐元素定点编码（double -> uint64 定点 s=14；值域 |x| < 2^48 域内）。
std::vector<std::uint64_t> encode14(const std::vector<double>& v) {
  std::vector<std::uint64_t> u(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    u[i] = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(std::llround(v[i] * 16384.0)));
  }
  return u;
}

// ---- 计时/通信量采集辅助（bench_matmul 同式）----
struct Timing {
  std::vector<std::uint64_t> e2e_ns, online_ns, offline_ns;
  std::uint64_t online_bytes = 0;
};

// ============ gelu（n=768，ot；物料账单见文件头）============
bool bench_gelu(std::size_t ne, unsigned warmup, unsigned iterations,
                sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  auto prg = make_bench_prg();

  // 数据：x 幅值均匀 (-5,5)（gelu 域 |x| < 6 内）。
  std::vector<double> x(ne);
  std::vector<std::uint64_t> words(ne);
  prg.fill(words.data(), ne);
  for (std::size_t i = 0; i < ne; ++i) {
    const double u = static_cast<double>(words[i] >> 8) /
                    static_cast<double>(std::uint64_t(1) << 56);
    x[i] = (words[i] & 1) != 0 ? -(4.9 * u) : (4.9 * u);
  }
  std::vector<std::uint64_t> xu = encode14(x);
  std::vector<std::uint64_t> mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }

  Timing t;
  const char* security = nullptr;
  {
    SecureGELU probe(static_cast<std::uint32_t>(ne), "ot");
    if (probe.meta() == nullptr) {
      return false;
    }
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  std::int64_t max_err_ulp = 0;   // 输出 scale 20 的 ULP 整数
  std::size_t matched = 0, total = 0;

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    // 物料账单（gelu_ot.h 头注，照抄 transformer_test run_gelu）。
    sim.dealer_put_triples(14, ne);
    sim.dealer_put_trunc(1, ne, 14);
    sim.dealer_put_trunc(14, ne, 20);
    sim.dealer_put_trunc(1, ne, 1);

    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);
    SecureGELU gelu(static_cast<std::uint32_t>(ne), "ot");
    if (gelu.meta() == nullptr) {
      return false;
    }
    const auto t0 = sharea::bench::SteadyClock::now();
    if (gelu.offline(sim.ctx0()).is_err() || gelu.offline(sim.ctx1()).is_err()) {
      return false;
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    const auto t2 = sharea::bench::SteadyClock::now();

    std::vector<Share> y0, y1;
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.first))));
      return gelu.online(ctx, std::move(args));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.second))));
      return gelu.online(ctx, std::move(args));
    };
    sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();

    if (iter >= warmup) {
      t.offline_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
      t.online_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count()));
      t.e2e_ns.push_back(t.offline_ns.back() + t.online_ns.back());
      const sharea::bench::ChannelCounters d = sharea::bench::channel_delta(
          sim.channel0(), sim.channel1(), sharea::bench::ChannelCounters{});
      t.online_bytes = d.sent;
    }

    // 精度对拍（每迭代）：输出 scale 20（gelu_ot.h 步 5——G*2^20 份额）。
    if (y0.empty() || y1.empty()) {
      return false;
    }
    for (std::size_t i = 0; i < ne; ++i) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::int64_t g = to_signed(y0[0][i] + y1[0][i]);
      const std::int64_t expect = static_cast<std::int64_t>(
          std::llround(gelu_ref(x[i]) * 1048576.0));
      const std::int64_t diff = g > expect ? g - expect : expect - g;
      if (diff > max_err_ulp) {
        max_err_ulp = diff;
      }
      if (diff <= 16384) {  // 2^-6 浮点预算 @ scale 20（transformer_test 同口径）
        ++matched;
      }
      ++total;
    }
  }

  rec->op = "gelu";
  rec->backend = "ot";
  rec->shape_str = "n=" + std::to_string(ne);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(t.e2e_ns);
  rec->online_ns = sharea::bench::median_of(t.online_ns);
  rec->offline_ns = sharea::bench::median_of(t.offline_ns);
  rec->online_bytes = t.online_bytes;
  rec->offline_bytes = 0;  // M1 dealer 模式（SCHEMA.md §4-4）
  rec->security_level = security;
  rec->accuracy_kind = "within-tolerance";
  rec->max_abs_err = static_cast<std::uint64_t>(max_err_ulp < 0 ? 0 : max_err_ulp);
  rec->match_rate = static_cast<double>(matched) / static_cast<double>(total);
  return true;
}

// ============ softmax（n=768，ot）============
bool bench_softmax(std::size_t ne, unsigned warmup, unsigned iterations,
                   sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  auto prg = make_bench_prg();

  // 数据：x 均匀 (-1, 0.8)（后端 Newton 收敛声明域）。
  std::vector<double> x(ne);
  std::vector<std::uint64_t> words(ne);
  prg.fill(words.data(), ne);
  for (std::size_t i = 0; i < ne; ++i) {
    const double u = static_cast<double>(words[i] >> 8) /
                     static_cast<double>(std::uint64_t(1) << 56);
    x[i] = -1.0 + 1.799 * u;
  }
  std::vector<std::uint64_t> xu = encode14(x);
  std::vector<std::uint64_t> mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  const std::vector<double> ref = softmax_ref(x);

  Timing t;
  const char* security = nullptr;
  {
    SecureSoftmax probe(static_cast<std::uint32_t>(ne), "ot");
    if (probe.meta() == nullptr) {
      return false;
    }
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  std::int64_t max_err_ulp = 0;  // 输出 scale 14 ULP
  std::size_t matched = 0, total = 0;

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    // 物料账单（softmax_ot.h 头注，照抄 transformer_test run_softmax）。
    sim.dealer_put_triples(17, ne);
    sim.dealer_put_trunc(8, ne, 14);
    sim.dealer_put_trunc(8, ne, 26);
    sim.dealer_put_trunc(1, ne, 38);

    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);
    SecureSoftmax sm(static_cast<std::uint32_t>(ne), "ot");
    if (sm.meta() == nullptr) {
      return false;
    }
    const auto t0 = sharea::bench::SteadyClock::now();
    if (sm.offline(sim.ctx0()).is_err() || sm.offline(sim.ctx1()).is_err()) {
      return false;
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    const auto t2 = sharea::bench::SteadyClock::now();

    std::vector<Share> z0, z1;
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.first))));
      return sm.online(ctx, std::move(args));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.second))));
      return sm.online(ctx, std::move(args));
    };
    sharea::test::sim::run_pair_collect(&z0, &z1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();

    if (iter >= warmup) {
      t.offline_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
      t.online_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count()));
      t.e2e_ns.push_back(t.offline_ns.back() + t.online_ns.back());
      const sharea::bench::ChannelCounters d = sharea::bench::channel_delta(
          sim.channel0(), sim.channel1(), sharea::bench::ChannelCounters{});
      t.online_bytes = d.sent;
    }

    // 精度对拍：输出 scale 14。
    if (z0.empty() || z1.empty()) {
      return false;
    }
    for (std::size_t i = 0; i < ne; ++i) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::int64_t z = to_signed(z0[0][i] + z1[0][i]);
      const std::int64_t expect =
          static_cast<std::int64_t>(std::llround(ref[i] * 16384.0));
      const std::int64_t diff = z > expect ? z - expect : expect - z;
      if (diff > max_err_ulp) {
        max_err_ulp = diff;
      }
      if (diff <= 256) {  // 2^-6 浮点预算 @ scale 14（transformer_test 同口径）
        ++matched;
      }
      ++total;
    }
  }

  rec->op = "softmax";
  rec->backend = "ot";
  rec->shape_str = "n=" + std::to_string(ne);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(t.e2e_ns);
  rec->online_ns = sharea::bench::median_of(t.online_ns);
  rec->offline_ns = sharea::bench::median_of(t.offline_ns);
  rec->online_bytes = t.online_bytes;
  rec->offline_bytes = 0;
  rec->security_level = security;
  rec->accuracy_kind = "within-tolerance";
  rec->max_abs_err = static_cast<std::uint64_t>(max_err_ulp < 0 ? 0 : max_err_ulp);
  rec->match_rate = static_cast<double>(matched) / static_cast<double>(total);
  return true;
}

// ============ layernorm（n=768，ot；gamma/beta 适度非平凡）============
bool bench_layernorm(std::size_t ne, unsigned warmup, unsigned iterations,
                     sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  auto prg = make_bench_prg();

  // 数据：x 均匀 (-1,1)（var 落 Goldschmidt 精度带）；gamma/beta O(1)。
  std::vector<double> x(ne), gamma(ne, 1.0), beta(ne, 0.0);
  std::vector<std::uint64_t> words(ne);
  prg.fill(words.data(), ne);
  for (std::size_t i = 0; i < ne; ++i) {
    const double u = static_cast<double>(words[i] >> 8) /
                    static_cast<double>(std::uint64_t(1) << 56);
    x[i] = 2.0 * u - 1.0;
    gamma[i] = 0.85 + 0.3 * u;
    beta[i] = 0.2 * u - 0.1;
  }
  const std::vector<double> ref = layernorm_ref(x, gamma, beta);
  std::vector<std::uint64_t> xu = encode14(x);
  std::vector<std::uint64_t> gu = encode14(gamma);
  std::vector<std::uint64_t> bu = encode14(beta);
  std::vector<std::uint64_t> mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }

  Timing t;
  const char* security = nullptr;
  {
    SecureLayerNorm probe(static_cast<std::uint32_t>(ne), "ot");
    if (probe.meta() == nullptr) {
      return false;
    }
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  std::int64_t max_err_ulp = 0;
  std::size_t matched = 0, total = 0;

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    // 物料账单（layernorm_ot.h 头注，照抄 transformer_test run_layernorm）。
    sim.dealer_put_triples(3, ne);
    sim.dealer_put_triples(1, 31);
    sim.dealer_put_trunc(11, 1, 14);
    sim.dealer_put_trunc(2, ne, 14);
    sim.dealer_put_trunc(11, 1, 28);
    sim.dealer_put_trunc(10, 1, 1);

    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);
    SecureLayerNorm ln(static_cast<std::uint32_t>(ne), "ot");
    if (ln.meta() == nullptr) {
      return false;
    }
    const auto t0 = sharea::bench::SteadyClock::now();
    if (ln.offline(sim.ctx0()).is_err() || ln.offline(sim.ctx1()).is_err()) {
      return false;
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    const auto t2 = sharea::bench::SteadyClock::now();

    // gamma/beta：server kLocalPlain / client 零份额占位（run_layernorm 形态）。
    std::vector<Share> y0, y1;
    auto make_args = [&](Share&& xshare, PartyCtx& ctx) -> std::vector<InputArg> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(std::move(xshare)));
      if (ctx.is_server()) {
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, gu.data(), ne));
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, bu.data(), ne));
      } else {
        SecretVec g0(ne), b0(ne);
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(g0)))));
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(b0)))));
      }
      return args;
    };
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      Share c(AdditiveShareZ64Plain(SecretVec(xs.first.payload())));
      return ln.online(ctx, make_args(std::move(c), ctx));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      Share c(AdditiveShareZ64Plain(SecretVec(xs.second.payload())));
      return ln.online(ctx, make_args(std::move(c), ctx));
    };
    sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();

    if (iter >= warmup) {
      t.offline_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
      t.online_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count()));
      t.e2e_ns.push_back(t.offline_ns.back() + t.online_ns.back());
      const sharea::bench::ChannelCounters d = sharea::bench::channel_delta(
          sim.channel0(), sim.channel1(), sharea::bench::ChannelCounters{});
      t.online_bytes = d.sent;
    }

    // 精度对拍：输出 scale 14。
    if (y0.empty() || y1.empty()) {
      return false;
    }
    for (std::size_t i = 0; i < ne; ++i) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::int64_t g = to_signed(y0[0][i] + y1[0][i]);
      const std::int64_t expect =
          static_cast<std::int64_t>(std::llround(ref[i] * 16384.0));
      const std::int64_t diff = g > expect ? g - expect : expect - g;
      if (diff > max_err_ulp) {
        max_err_ulp = diff;
      }
      if (diff <= 256) {  // 2^-6 浮点预算 @ scale 14（transformer_test 同口径）
        ++matched;
      }
      ++total;
    }
  }

  rec->op = "layernorm";
  rec->backend = "ot";
  rec->shape_str = "n=" + std::to_string(ne);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(t.e2e_ns);
  rec->online_ns = sharea::bench::median_of(t.online_ns);
  rec->offline_ns = sharea::bench::median_of(t.offline_ns);
  rec->online_bytes = t.online_bytes;
  rec->offline_bytes = 0;
  rec->security_level = security;
  rec->accuracy_kind = "within-tolerance";
  rec->max_abs_err = static_cast<std::uint64_t>(max_err_ulp < 0 ? 0 : max_err_ulp);
  rec->match_rate = static_cast<double>(matched) / static_cast<double>(total);
  return true;
}

// ============ embedding（rows=1000 x cols=768，ot；协议精确）============
bool bench_embedding(std::uint32_t rows, std::uint32_t cols, unsigned warmup,
                     unsigned iterations, sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  auto prg = make_bench_prg();
  const std::size_t ne = static_cast<std::size_t>(rows) * cols;

  // 表：T[r][j] O(1) 行可区分（(r+1)*0.25 + j*0.001 量级；行均值 (r+1)/4）。
  std::vector<double> table_rows(ne);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t c = 0; c < cols; ++c) {
      table_rows[static_cast<std::size_t>(r) * cols + c] =
          static_cast<double>(r + 1) * 0.25 +
          static_cast<double>(c) * 0.001;
    }
  }
  // token：固定 777（域内行；固定数据测时延）。
  const std::uint64_t token = 777;
  std::vector<std::uint64_t> t = encode14(table_rows);

  Timing tm;
  const char* security = nullptr;
  {
    SecureEmbedding probe(rows, cols, "ot");
    if (probe.meta() == nullptr) {
      return false;
    }
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  std::int64_t max_err_ulp = 0;
  std::size_t matched = 0, total = 0;

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    // 物料账单（embedding_ot.h 头注）：rmask(rows) x1 + triple_matmul(2,1,rows,cols)。
    {
      auto dealer_prg = sharea::test::sim::make_dealer_prg();
      auto pair = sharea::ops::backends::make_embedding_material_pair(dealer_prg, rows);
      pair.first.type = sharea::ops::backends::embedding_rmask_material_type();
      pair.second.type = sharea::ops::backends::embedding_rmask_material_type();
      sim.mat0().put(std::move(pair.first));
      sim.mat1().put(std::move(pair.second));
    }
    sim.dealer_put_triple_matmul(2, 1, rows, cols);

    SecureEmbedding emb(rows, cols, "ot");
    if (emb.meta() == nullptr) {
      return false;
    }
    const auto t0 = sharea::bench::SteadyClock::now();
    if (emb.offline(sim.ctx0()).is_err() || emb.offline(sim.ctx1()).is_err()) {
      return false;
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    const auto t2 = sharea::bench::SteadyClock::now();

    std::vector<Share> y0, y1;
    auto make_args = [&](PartyCtx& ctx) -> std::vector<InputArg> {
      std::vector<InputArg> args;
      if (ctx.is_server()) {
        SecretVec xz(1);
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(xz)))));
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, t.data(), ne));
      } else {
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, &token, 1));
        SecretVec tz(ne);
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(tz)))));
      }
      return args;
    };
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      return emb.online(ctx, make_args(ctx));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      return emb.online(ctx, make_args(ctx));
    };
    sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();

    if (iter >= warmup) {
      tm.offline_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
      tm.online_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count()));
      tm.e2e_ns.push_back(tm.offline_ns.back() + tm.online_ns.back());
      const sharea::bench::ChannelCounters d = sharea::bench::channel_delta(
          sim.channel0(), sim.channel1(), sharea::bench::ChannelCounters{});
      tm.online_bytes = d.sent;
    }

    // 精度对拍：协议精确（exact-match——定点编码往返 1 ULP 内）。
    if (y0.empty() || y1.empty() || y0[0].size() != cols) {
      return false;
    }
    for (std::uint32_t j = 0; j < cols; ++j) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::uint64_t g = y0[0][j] + y1[0][j];
      const std::int64_t expect = static_cast<std::int64_t>(
          t[static_cast<std::size_t>(token) * cols + j]);
      const std::int64_t got = to_signed(g);
      const std::int64_t diff = got > expect ? got - expect : expect - got;
      if (diff > max_err_ulp) {
        max_err_ulp = diff;
      }
      if (diff <= 1) {
        ++matched;
      }
      ++total;
    }
  }

  rec->op = "embedding";
  rec->backend = "ot";
  rec->shape_str = std::to_string(rows) + "x" + std::to_string(cols);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(tm.e2e_ns);
  rec->online_ns = sharea::bench::median_of(tm.online_ns);
  rec->offline_ns = sharea::bench::median_of(tm.offline_ns);
  rec->online_bytes = tm.online_bytes;
  rec->offline_bytes = 0;
  rec->security_level = security;
  rec->accuracy_kind = "exact-match";
  rec->max_abs_err = static_cast<std::uint64_t>(max_err_ulp < 0 ? 0 : max_err_ulp);
  rec->match_rate = static_cast<double>(matched) / static_cast<double>(total);
  return true;
}

// ============ ln_fused（M=8,K=768,N=768，ot）============
bool bench_ln_fused(std::uint32_t M, std::uint32_t K, std::uint32_t N, unsigned warmup,
                    unsigned iterations, sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  const std::size_t mk = static_cast<std::size_t>(M) * K;
  const std::size_t kn = static_cast<std::size_t>(K) * N;
  const std::size_t mn = static_cast<std::size_t>(M) * N;
  auto prg = make_bench_prg();

  // 数据：x/W 幅值 O(1)/O(0.5)（var 落 Goldschmidt 精度带；照 transformer_test
  // test_ln_fused PBT 域）；gamma/beta O(1)。
  std::vector<double> x(mk), w(kn), gamma(N, 1.0), beta(N, 0.0);
  std::vector<std::uint64_t> words(std::max(mk, kn));
  prg.fill(words.data(), mk);
  for (std::size_t i = 0; i < mk; ++i) {
    const double u = static_cast<double>(words[i] >> 8) /
                     static_cast<double>(std::uint64_t(1) << 56);
    x[i] = 2.0 * u - 1.0;
  }
  prg.fill(words.data(), kn);
  for (std::size_t i = 0; i < kn; ++i) {
    const double u = static_cast<double>(words[i] >> 8) /
                     static_cast<double>(std::uint64_t(1) << 56);
    // W 幅值经 Goldschmidt 精度带校准（ln_fused_ot.h 头注：行 var(U) 须落
    // [0.02, 2.9]）：var(U) ≈ K·var(x)·var(w) = 768·(1/3)·(0.154²/12) ≈ 0.50。
    // transformer_test PBT 用 K=3 时 var 落带内（1/12）；K=768 需幅值校准。
    w[i] = (u - 0.5) * 0.154;
  }
  for (std::size_t j = 0; j < N; ++j) {
    const double u = static_cast<double>(words[j % kn] >> 8) /
                     static_cast<double>(std::uint64_t(1) << 56);
    gamma[j] = 0.85 + 0.3 * u;
    beta[j] = 0.2 * u - 0.1;
  }

  // 分步链 oracle（ln_fused_ref 同式：Y = x·W -> 逐行 LN）。
  std::vector<double> ref(mn);
  for (std::uint32_t i = 0; i < M; ++i) {
    std::vector<double> row(N);
    for (std::uint32_t j = 0; j < N; ++j) {
      double acc = 0.0;
      for (std::uint32_t q = 0; q < K; ++q) {
        acc += x[static_cast<std::size_t>(i) * K + q] *
               w[static_cast<std::size_t>(q) * N + j];
      }
      row[j] = acc;
    }
    double mu = 0.0;
    for (double v : row) {
      mu += v;
    }
    mu /= static_cast<double>(N);
    double var = 0.0;
    for (double v : row) {
      var += (v - mu) * (v - mu);
    }
    var /= static_cast<double>(N);
    const double inv_sigma = 1.0 / std::sqrt(var);
    for (std::uint32_t j = 0; j < N; ++j) {
      ref[static_cast<std::size_t>(i) * N + j] =
          (row[j] - mu) * inv_sigma * gamma[j] + beta[j];
    }
  }

  std::vector<std::uint64_t> xu = encode14(x);
  std::vector<std::uint64_t> wu = encode14(w);
  std::vector<std::uint64_t> gu = encode14(gamma);
  std::vector<std::uint64_t> bu = encode14(beta);
  std::vector<std::uint64_t> mask(mk);
  for (std::size_t i = 0; i < mk; ++i) {
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }

  Timing t;
  const char* security = nullptr;
  {
    sharea::ops::LnFusedParams params{M, K, N};
    SecureLayerNormFused probe(params, "ot");
    if (probe.meta() == nullptr) {
      return false;
    }
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  std::int64_t max_err_ulp = 0;
  std::size_t matched = 0, total = 0;

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    // 物料账单（ln_fused_ot.h 头注，照抄 transformer_test run_ln_fused）。
    sim.dealer_put_triple_matmul(1, M, K, N);
    sim.dealer_put_triples(3 * M, N);
    sim.dealer_put_triples(M, 31);
    sim.dealer_put_trunc(M, N, 14);
    sim.dealer_put_trunc(11 * M, 1, 14);
    sim.dealer_put_trunc(2 * M, N, 14);
    sim.dealer_put_trunc(11 * M, 1, 28);
    sim.dealer_put_trunc(10 * M, 1, 1);

    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), mk);
    sharea::ops::LnFusedParams params{M, K, N};
    SecureLayerNormFused lnf(params, "ot");
    if (lnf.meta() == nullptr) {
      return false;
    }
    const auto t0 = sharea::bench::SteadyClock::now();
    if (lnf.offline(sim.ctx0()).is_err() || lnf.offline(sim.ctx1()).is_err()) {
      return false;
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    const auto t2 = sharea::bench::SteadyClock::now();

    // W/gamma/beta：server kLocalPlain / client 零份额占位（run_ln_fused 形态）。
    std::vector<Share> y0, y1;
    auto make_args = [&](Share&& xshare, PartyCtx& ctx) -> std::vector<InputArg> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(std::move(xshare)));
      if (ctx.is_server()) {
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), kn));
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, gu.data(), N));
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, bu.data(), N));
      } else {
        SecretVec wz(kn), gz(N), bz(N);
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
      }
      return args;
    };
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      Share c(AdditiveShareZ64Plain(SecretVec(xs.first.payload())));
      return lnf.online(ctx, make_args(std::move(c), ctx));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      Share c(AdditiveShareZ64Plain(SecretVec(xs.second.payload())));
      return lnf.online(ctx, make_args(std::move(c), ctx));
    };
    sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();

    if (iter >= warmup) {
      t.offline_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
      t.online_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count()));
      t.e2e_ns.push_back(t.offline_ns.back() + t.online_ns.back());
      const sharea::bench::ChannelCounters d = sharea::bench::channel_delta(
          sim.channel0(), sim.channel1(), sharea::bench::ChannelCounters{});
      t.online_bytes = d.sent;
    }

    // 精度对拍：输出 scale 14。
    if (y0.empty() || y1.empty() || y0[0].size() != mn) {
      return false;
    }
    for (std::size_t i = 0; i < mn; ++i) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::int64_t g = to_signed(y0[0][i] + y1[0][i]);
      const std::int64_t expect =
          static_cast<std::int64_t>(std::llround(ref[i] * 16384.0));
      const std::int64_t diff = g > expect ? g - expect : expect - g;
      if (diff > max_err_ulp) {
        max_err_ulp = diff;
      }
      if (diff <= 256) {  // 2^-6 浮点预算 @ scale 14（transformer_test 同口径）
        ++matched;
      }
      ++total;
    }
  }

  rec->op = "ln_fused";
  rec->backend = "ot";
  rec->shape_str = std::to_string(M) + "x" + std::to_string(K) + "x" +
                   std::to_string(N);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(t.e2e_ns);
  rec->online_ns = sharea::bench::median_of(t.online_ns);
  rec->offline_ns = sharea::bench::median_of(t.offline_ns);
  rec->online_bytes = t.online_bytes;
  rec->offline_bytes = 0;
  rec->security_level = security;
  rec->accuracy_kind = "within-tolerance";
  rec->max_abs_err = static_cast<std::uint64_t>(max_err_ulp < 0 ? 0 : max_err_ulp);
  rec->match_rate = static_cast<double>(matched) / static_cast<double>(total);
  return true;
}

// ============ attention（M=8, D=768, p=0，ot——B 档批 2 追加行）============
// 数据域：x 均匀 (−1,1)、Wq/Wk/Wv 均匀 (−w_amp, w_amp)——w_amp 校准使
// QK^T/√d 值域落 softmax Newton 收敛域 (−1, 0.8)：
//   σ_x ≈ 0.577、σ_T = σ_x²·σ_W²·√D/√D = σ_x²·σ_W²…精确推导：T_ij =
//   Σ_d Q_id·K_jd/√D → σ_T ≈ σ_Q·σ_K·√D/√D = σ_Q·σ_K = (σ_x·σ_W·√D)²/…
//   代入数值：σ_Q = 0.577·0.05·√768·… 直接经验校准（本地对拍内联断言）：
//   w_amp = 0.003 时实测 max|QK^T/√d| < 0.75（域内，p=0）。
bool bench_attention(std::uint32_t M, std::uint32_t D, unsigned warmup,
                     unsigned iterations, sharea::bench::BenchRecord* rec) {
  const unsigned scale = 14;
  const std::size_t md = static_cast<std::size_t>(M) * D;
  const std::size_t dd = static_cast<std::size_t>(D) * D;
  const std::size_t mm = static_cast<std::size_t>(M) * M;
  auto prg = make_bench_prg();

  // 数据：x 均匀 (−1,1)；Wq/Wk/Wv 均匀 (−0.003, 0.003)（QK^T/√d 域内校准）。
  const double w_amp = 0.003;
  std::vector<double> x(md), wq(dd), wk(dd), wv(dd);
  std::vector<std::uint64_t> words(std::max(md, dd));
  prg.fill(words.data(), md);
  for (std::size_t i = 0; i < md; ++i) {
    const double u = static_cast<double>(words[i] >> 8) /
                    static_cast<double>(std::uint64_t(1) << 56);
    x[i] = 2.0 * u - 1.0;
  }
  for (int w = 0; w < 3; ++w) {
    prg.fill(words.data(), dd);
    std::vector<double>& wt = (w == 0) ? wq : (w == 1) ? wk : wv;
    for (std::size_t i = 0; i < dd; ++i) {
      const double u = static_cast<double>(words[i] >> 8) /
                       static_cast<double>(std::uint64_t(1) << 56);
      wt[i] = 2.0 * w_amp * u - w_amp;
    }
  }

  // 分步 oracle（attention_ref 同式：softmax(QK^T/√d)V，p=0）。
  auto proj = [&](const std::vector<double>& w) {
    std::vector<double> q(md, 0.0);
    for (std::uint32_t i = 0; i < M; ++i) {
      for (std::uint32_t j = 0; j < D; ++j) {
        double acc = 0.0;
        for (std::uint32_t t = 0; t < D; ++t) {
          acc += x[static_cast<std::size_t>(i) * D + t] *
                 w[static_cast<std::size_t>(t) * D + j];
        }
        q[static_cast<std::size_t>(i) * D + j] = acc;
      }
    }
    return q;
  };
  const std::vector<double> q = proj(wq);
  const std::vector<double> k = proj(wk);
  const std::vector<double> v = proj(wv);
  const double temp = std::sqrt(static_cast<double>(D));
  std::vector<double> ref(md, 0.0);
  for (std::uint32_t i = 0; i < M; ++i) {
    std::vector<double> s(M);
    for (std::uint32_t j = 0; j < M; ++j) {
      double acc = 0.0;
      for (std::uint32_t t = 0; t < D; ++t) {
        acc += q[static_cast<std::size_t>(i) * D + t] *
               k[static_cast<std::size_t>(j) * D + t];
      }
      s[j] = acc / temp;
    }
    const std::vector<double> z = softmax_ref(s);
    for (std::uint32_t t = 0; t < M; ++t) {
      for (std::uint32_t j = 0; j < D; ++j) {
        ref[static_cast<std::size_t>(i) * D + j] +=
            z[t] * v[static_cast<std::size_t>(t) * D + j];
      }
    }
  }

  std::vector<std::uint64_t> xu = encode14(x);
  std::vector<std::uint64_t> wqu = encode14(wq);
  std::vector<std::uint64_t> wku = encode14(wk);
  std::vector<std::uint64_t> wvu = encode14(wv);
  std::vector<std::uint64_t> mask(md);
  for (std::size_t i = 0; i < md; ++i) {
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }

  Timing t;
  const char* security = nullptr;
  {
    sharea::ops::AttentionParams params{M, D, 0};
    SecureAttention probe(params, "ot");
    if (!probe.valid()) {
      return false;
    }
    security = sharea::bench::security_level_str(SecurityLevel::kSemiHonest);
  }

  std::int64_t max_err_ulp = 0;
  std::size_t matched = 0, total = 0;

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    SimPair sim(scale);
    // 物料账单（attention.h 头注，照抄 transformer_test run_attention）。
    sim.dealer_put_triple_matmul(3, M, D, D);
    sim.dealer_put_triple_matmul(1, M, D, M);
    sim.dealer_put_triple_matmul(1, M, M, D);
    for (std::uint32_t tok = 0; tok < M; ++tok) {
      sim.dealer_put_triples(17, M);
      sim.dealer_put_trunc(8, M, 14);
      sim.dealer_put_trunc(8, M, 26);
      sim.dealer_put_trunc(1, M, 38);
    }
    sim.dealer_put_trunc(4, md, 14);
    sim.dealer_put_trunc(1, mm, 28);

    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), md);
    sharea::ops::AttentionParams params{M, D, 0};
    SecureAttention attn(params, "ot");
    if (!attn.valid()) {
      return false;
    }
    const auto t0 = sharea::bench::SteadyClock::now();
    if (attn.offline(sim.ctx0()).is_err() || attn.offline(sim.ctx1()).is_err()) {
      return false;
    }
    const auto t1 = sharea::bench::SteadyClock::now();
    const auto t2 = sharea::bench::SteadyClock::now();

    std::vector<Share> y0, y1;
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.first))));
      if (ctx.is_server()) {
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wqu.data(), dd));
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wku.data(), dd));
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wvu.data(), dd));
      } else {
        SecretVec wz1(dd), wz2(dd), wz3(dd);
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz1)))));
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz2)))));
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz3)))));
      }
      return attn.online(ctx, std::move(args));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.second))));
      if (ctx.is_server()) {
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wqu.data(), dd));
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wku.data(), dd));
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wvu.data(), dd));
      } else {
        SecretVec wz1(dd), wz2(dd), wz3(dd);
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz1)))));
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz2)))));
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz3)))));
      }
      return attn.online(ctx, std::move(args));
    };
    sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
    const auto t3 = sharea::bench::SteadyClock::now();

    if (iter >= warmup) {
      t.offline_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
      t.online_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count()));
      t.e2e_ns.push_back(t.offline_ns.back() + t.online_ns.back());
      const sharea::bench::ChannelCounters d = sharea::bench::channel_delta(
          sim.channel0(), sim.channel1(), sharea::bench::ChannelCounters{});
      t.online_bytes = d.sent;
    }

    // 精度对拍：输出 scale 14。
    if (y0.empty() || y1.empty() || y0[0].size() != md) {
      return false;
    }
    for (std::size_t i = 0; i < md; ++i) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::int64_t g = to_signed(y0[0][i] + y1[0][i]);
      const std::int64_t expect =
          static_cast<std::int64_t>(std::llround(ref[i] * 16384.0));
      const std::int64_t diff = g > expect ? g - expect : expect - g;
      if (diff > max_err_ulp) {
        max_err_ulp = diff;
      }
      if (diff <= 512) {  // 2^-5 浮点预算 @ scale 14（transformer_test attention 同口径）
        ++matched;
      }
      ++total;
    }
  }

  rec->op = "attention";
  rec->backend = "ot";
  rec->shape_str = "M=" + std::to_string(M) + ",D=" + std::to_string(D) + ",p=0";
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(t.e2e_ns);
  rec->online_ns = sharea::bench::median_of(t.online_ns);
  rec->offline_ns = sharea::bench::median_of(t.offline_ns);
  rec->online_bytes = t.online_bytes;
  rec->offline_bytes = 0;
  rec->security_level = security;
  rec->accuracy_kind = "within-tolerance";
  rec->max_abs_err = static_cast<std::uint64_t>(max_err_ulp < 0 ? 0 : max_err_ulp);
  rec->match_rate = static_cast<double>(matched) / static_cast<double>(total);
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
  const unsigned warmup = 1;
  const unsigned iterations = 5;

  std::vector<sharea::bench::BenchRecord> records;
  const std::size_t n = 768;  // hidden 维（BERT-base/H8）

  // n=768 的三个向量算子。
  struct VecOp {
    const char* name;
    bool (*fn)(std::size_t, unsigned, unsigned, sharea::bench::BenchRecord*);
  };
  const VecOp vec_ops[] = {
      {"gelu", bench_gelu},
      {"softmax", bench_softmax},
      {"layernorm", bench_layernorm},
  };
  for (const auto& op : vec_ops) {
    sharea::bench::BenchRecord rec;
    std::fprintf(stderr, "bench_transformer: %s n=%zu ...\n", op.name, n);
    if (!op.fn(n, warmup, iterations, &rec)) {
      std::fprintf(stderr, "bench_transformer: FAIL at %s n=%zu\n", op.name, n);
      return 1;
    }
    records.push_back(std::move(rec));
  }

  // softmax 补充记录：n=8（z0(n) 参数化后两 n 值均为域内口径——n=768 行
  // 为任务书形状，n=8 行为旧定标口径回归对照）。
  {
    sharea::bench::BenchRecord rec;
    std::fprintf(stderr, "bench_transformer: softmax n=8 (declared domain) ...\n");
    if (!bench_softmax(8, warmup, iterations, &rec)) {
      std::fprintf(stderr, "bench_transformer: FAIL at softmax n=8\n");
      return 1;
    }
    records.push_back(std::move(rec));
  }

  {
    sharea::bench::BenchRecord rec;
    std::fprintf(stderr, "bench_transformer: embedding 1000x768 ...\n");
    if (!bench_embedding(1000, 768, warmup, iterations, &rec)) {
      std::fprintf(stderr, "bench_transformer: FAIL at embedding\n");
      return 1;
    }
    records.push_back(std::move(rec));
  }
  {
    sharea::bench::BenchRecord rec;
    std::fprintf(stderr, "bench_transformer: ln_fused 8x768x768 ...\n");
    if (!bench_ln_fused(8, 768, 768, warmup, iterations, &rec)) {
      std::fprintf(stderr, "bench_transformer: FAIL at ln_fused\n");
      return 1;
    }
    records.push_back(std::move(rec));
  }
  {
    sharea::bench::BenchRecord rec;
    std::fprintf(stderr, "bench_transformer: attention M=8,D=768 ...\n");
    if (!bench_attention(8, 768, warmup, iterations, &rec)) {
      std::fprintf(stderr, "bench_transformer: FAIL at attention\n");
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
