// benchmarks/bench_bert.cpp —— BERT 端到端基准驱动（development-plan.md
// §6.4-6、§4.1 BERT-base 对齐、§4.3；schema 见 benchmarks/SCHEMA.md v1.1
// ——network 字段 lan/wan-shaped）
//
// 合成 BERT-mini（kind="e2e"；自包含——权重 C++ 固定种子生成，不依赖外部
// 数据文件）：
//   vocab=1000、hidden=768、M=8（token 批）、2 层；
//   层链（scale 14）：
//     embedding -> 每层 [ln_fused1(.W1,g1,b1) -> gelu -> 截 6 位(20->14)
//     -> ln_fused2(.W2,g2,b2)] x2 -> final matmul(.W_out 768x1000)
//     -> 截 14 位(raw 2s -> s) -> reveal logits。
//
// 权重：double 域固定种子生成（N(0,0.1)/N(0,0.05)/gamma~1/beta~0——Box-Muller
// 从固定种子 Prg 均匀 word 推高斯）；embedding 表 O(1) 行可区分。
// W/gamma/beta/T 走 server kLocalPlain + client 零份额占位
// （transformer_test run_ln_fused/run_embedding 同形态）。
//
// 链级截断路线（照抄 tests/ops_test.cc "mini 网络层链"的 trunc 用法）：
//   dealer_put_trunc 入池（受限域 rho 均匀采样） + share 层
//   trunc_share(share, s, ctx.party(), ctx.pool())——公开常数 P0 单方承担
//   不涉及（截断协议内部公开值处理在 truncation.cpp，调用方零常数）。
//
// 测量口径（SCHEMA.md §4 冻结，同 bench_matmul）：warmup=1、iterations=5、
// steady_clock 中位数；offline = 各 kernel.offline 合计、online = 全链
// online 调用时延、e2e = 合计；通信量 channel_delta 双方合计；dealer 物料
// 生成不计入任何时延段。
//
// 精度：对拍 oracle = float64 同链（明文 double 域同层链）；
//   accuracy = within-tolerance：max_abs_err 用 logits 的 scale 14 ULP
//   整数单位；match_rate = 容差内元素比率（容差 256 ULP @ 2^14 —— 链级
//   近似算子误差累积的宽限，如实记录实测值）。
#include <atomic>
#include <thread>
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
#include "ops/matmul/matmul.h"
#include "ops/transformer/embedding.h"
#include "ops/transformer/gelu.h"
#include "ops/transformer/ln_fused.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/truncation.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现链接锚（SCL_REGISTER_BACKEND 所在 TU 的链接锚）。
#include "ops/backends/ot/embedding_ot.h"
#include "ops/backends/ot/gelu_ot.h"
#include "ops/backends/ot/ln_fused_ot.h"
#include "ops/backends/ot/matmul_ot.h"

using namespace sharea;
using sharea::ops::SecureEmbedding;
using sharea::ops::SecureGELU;
using sharea::ops::SecureLayerNormFused;
using sharea::ops::SecureMatMul;
using sharea::test::sim::SimPair;

namespace {

// ---- TU 拉入锚（静态库注册 TU 拉入）----
[[maybe_unused]] const volatile bool scl_tu_anchor_matmul_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_gelu_ot = [] {
  sharea::ops::backends::GeluOtBackend probe;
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

// ---- 模型配置（合成 BERT-mini）----
constexpr std::uint32_t kVocab = 1000;
constexpr std::uint32_t kHidden = 768;
constexpr std::uint32_t kBatch = 8;   // M：token 批
constexpr std::uint32_t kLayers = 2;   // 层数
constexpr unsigned kScale = 14;
constexpr unsigned kTolUlp = 512;      // logits scale 14 ULP 容差（2^-5——链级
                                       // 近似算子误差累积宽限，如实记录实测值）

// 基准数据/权重 PRG（固定种子：域 "BBT"——离线可复现）。
sharea::crypto::prg::Prg make_bench_prg() {
  const std::uint8_t seed[16] = {0x42, 0x42, 0x54, 0x21, 0x00, 0x00, 0x00, 0x00,
                                 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06};
  return sharea::crypto::prg::Prg(seed).derive_child(0xBACC, 0);
}

// Box-Muller：从两个 Prg 均匀 word 推一个 N(0,1)（固定种子确定性）。
double gauss_from(std::uint64_t wa, std::uint64_t wb) {
  const double u1 = (static_cast<double>(wa >> 11) + 0.5) /
                    static_cast<double>(std::uint64_t(1) << 53);  // (0,1]
  const double u2 = static_cast<double>(wb >> 11) /
                    static_cast<double>(std::uint64_t(1) << 53);  // [0,1)
  constexpr double kTwoPi = 6.283185307179586;
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
}

// 补码符号解释（环值 -> 有符号；transformer_test 同式）。
std::int64_t to_signed(std::uint64_t g) {
  if (g >= (std::uint64_t(1) << 63)) {
    return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
  }
  return static_cast<std::int64_t>(g);
}

// ---- 合成权重（double 域；固定种子）----
struct BertWeights {
  // embedding 表（vocab x hidden，O(1) 行可区分）。
  std::vector<double> emb;
  // 每层：W1/W2（hidden x hidden）、g1/b1/g2/b2（hidden）。
  std::vector<std::vector<double>> w1, w2;       // [layer][h*h]
  std::vector<std::vector<double>> g1, b1, g2, b2;  // [layer][h]
  // 输出头 W_out（hidden x vocab）。
  std::vector<double> wout;
};

BertWeights make_weights() {
  auto prg = make_bench_prg();
  BertWeights w;
  const std::size_t hh = static_cast<std::size_t>(kHidden) * kHidden;
  const std::size_t hv = static_cast<std::size_t>(kHidden) * kVocab;

  // embedding 表：O(1) 幅值、行可区分（均匀 (0.5, 1.5)——E[x²] ≈ 1.08；
  // 幅值经 ln_fused Goldschmidt 精度带校准，见下 W1 注）。
  w.emb.resize(static_cast<std::size_t>(kVocab) * kHidden);
  {
    auto prg_emb = make_bench_prg();
    std::vector<std::uint64_t> ew(static_cast<std::size_t>(kVocab) * 2);
    prg_emb.fill(ew.data(), ew.size());
    for (std::size_t i = 0; i < w.emb.size(); ++i) {
      const double u = static_cast<double>(ew[i % ew.size()] >> 8) /
                       static_cast<double>(std::uint64_t(1) << 56);
      // 行区分：每行整行加 (r mod 3)*0.33（0.5..1.5 域内行均值错开）。
      const std::size_t r = i / kHidden;
      w.emb[i] = 0.5 + u + 0.33 * static_cast<double>(r % 3);
    }
  }

  // 层权重：W ~ N(0,0.1)（sd 0.1）、gamma ~ N(1,0.05)、beta ~ N(0,0.05)。
  const std::size_t chunk = 1024;
  std::vector<std::uint64_t> wa(chunk), wb(chunk);
  std::size_t gi = 0, gj = 0;
  auto next_pair = [&]() -> std::pair<double, double> {
    if (gj + 1 >= chunk) {
      prg.fill(wa.data(), chunk);
      prg.fill(wb.data(), chunk);
      gj = 0;
      gi = (gi + 1) % chunk;
    }
    const double a = gauss_from(wa[gj], wb[gj]);
    const double b = gauss_from(wb[gj], wa[gj]);
    gj += 2;
    return {a, b};
  };
  auto fill_gauss = [&](std::vector<double>& v, std::size_t n, double sd) {
    v.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      const auto p = next_pair();
      v[i] = p.first * sd;
    }
  };
  auto fill_near = [&](std::vector<double>& v, std::size_t n, double mean, double sd) {
    v.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      const auto p = next_pair();
      v[i] = mean + p.second * sd;
    }
  };

  w.w1.resize(kLayers);
  w.w2.resize(kLayers);
  w.g1.resize(kLayers);
  w.b1.resize(kLayers);
  w.g2.resize(kLayers);
  w.b2.resize(kLayers);
  // 层权重 sd：Goldschmidt 精度带校准——lnf 输入行 U = x·W 的 var(U) =
  // K·E[x²]·σ² 须落 [0.02, 2.9]（ln_fused_ot.h 头注）：E[x²] ≈ 2.5（embedding
  // 幅值域 (0.5, 2.2) + LN 后输出 E[u²] ≈ 1.4 均适用）→ σ = 0.016 使
  // var(U) ≈ 768·2.5·0.00026 ≈ 0.5（带中点，双侧余量 >5x）。
  // gamma ~ N(1,0.05)、beta ~ N(0,0.05)（LN 参数 O(1) 域）。
  // W_out sd 0.03：logits 幅值 O(1)（768·2·0.0009 ≈ 1.4 var——定点 s=14 域内）。
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    fill_gauss(w.w1[l], hh, 0.016);
    fill_gauss(w.w2[l], hh, 0.016);
    fill_near(w.g1[l], kHidden, 1.0, 0.05);
    fill_near(w.b1[l], kHidden, 0.0, 0.05);
    fill_near(w.g2[l], kHidden, 1.0, 0.05);
    fill_near(w.b2[l], kHidden, 0.0, 0.05);
  }
  fill_gauss(w.wout, hv, 0.03);
  return w;
}

// token 序列（固定：8 个域内 id——测时延非随机性）。
std::vector<std::uint64_t> make_tokens() {
  return {777, 12, 345, 999, 500, 1, 256, 88};
}

// ---- float64 oracle（同链明文 double 域）----
std::vector<double> bert_ref(const BertWeights& w, const std::vector<std::uint64_t>& toks) {
  const std::size_t m = toks.size();
  const std::size_t h = kHidden;
  // embedding lookup。
  std::vector<double> cur(m * h);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < h; ++j) {
      cur[i * h + j] = w.emb[static_cast<std::size_t>(toks[i]) * h + j];
    }
  }
  const auto row_ln = [&](std::vector<double>& row, const std::vector<double>& g,
                          const std::vector<double>& b) {
    const std::size_t n = row.size();
    double mu = 0.0;
    for (double v : row) {
      mu += v;
    }
    mu /= static_cast<double>(n);
    double var = 0.0;
    for (double v : row) {
      var += (v - mu) * (v - mu);
    }
    var /= static_cast<double>(n);
    const double inv = 1.0 / std::sqrt(var);
    for (std::size_t j = 0; j < n; ++j) {
      row[j] = (row[j] - mu) * inv * g[j] + b[j];
    }
  };
  // 每层：t = LN(x.W1)；g = GELU(t)（输出语义值域 O(1)）；u = LN(g.W2)。
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    std::vector<double> t(m * h, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < h; ++j) {
        double acc = 0.0;
        for (std::size_t q = 0; q < h; ++q) {
          acc += cur[i * h + q] * w.w1[l][q * h + j];
        }
        t[i * h + j] = acc;
      }
      std::vector<double> row(t.begin() + static_cast<std::ptrdiff_t>(i * h),
                              t.begin() + static_cast<std::ptrdiff_t>((i + 1) * h));
      row_ln(row, w.g1[l], w.b1[l]);
      for (std::size_t j = 0; j < h; ++j) {
        t[i * h + j] = row[j];
      }
    }
    // GELU（oracle 公式——G(x)=0.5x(1+tanh(...))）。
    for (std::size_t i = 0; i < m * h; ++i) {
      const double x = t[i];
      const double u = 0.7978845608028654 * (x + 0.044715 * x * x * x);
      t[i] = 0.5 * x * (1.0 + std::tanh(u));
    }
    std::vector<double> u2v(m * h, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < h; ++j) {
        double acc = 0.0;
        for (std::size_t q = 0; q < h; ++q) {
          acc += t[i * h + q] * w.w2[l][q * h + j];
        }
        u2v[i * h + j] = acc;
      }
      std::vector<double> row(u2v.begin() + static_cast<std::ptrdiff_t>(i * h),
                              u2v.begin() + static_cast<std::ptrdiff_t>((i + 1) * h));
      row_ln(row, w.g2[l], w.b2[l]);
      for (std::size_t j = 0; j < h; ++j) {
        u2v[i * h + j] = row[j];
      }
    }
    cur = std::move(u2v);
  }
  // final matmul -> logits。
  std::vector<double> logits(m * kVocab, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < kVocab; ++j) {
      double acc = 0.0;
      for (std::size_t q = 0; q < h; ++q) {
        acc += cur[i * h + q] * w.wout[q * kVocab + j];
      }
      logits[i * kVocab + j] = acc;
    }
  }
  return logits;
}

// 逐元素定点编码（double -> uint64 定点 s=14）。
std::vector<std::uint64_t> encode14(const std::vector<double>& v) {
  std::vector<std::uint64_t> u(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    u[i] = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(std::llround(v[i] * 16384.0)));
  }
  return u;
}

// ---- 协议链驱动 ----
// 全链 kernels：embedding + 每层(ln_fused1 + gelu + trunc(20->14) + ln_fused2)
// + matmul + trunc(28->14)。e2e 一条记录。
bool bench_bert(unsigned warmup, unsigned iterations, sharea::bench::BenchRecord* rec) {
  const BertWeights w = make_weights();
  const std::vector<std::uint64_t> toks = make_tokens();
  const std::vector<double> ref = bert_ref(w, toks);

  // 定点编码（server 明文消费）。
  const std::vector<std::uint64_t> emb_u = encode14(w.emb);
  const std::vector<std::uint64_t> wout_u = encode14(w.wout);
  std::vector<std::vector<std::uint64_t>> w1_u(kLayers), w2_u(kLayers),
      g1_u(kLayers), b1_u(kLayers), g2_u(kLayers), b2_u(kLayers);
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    w1_u[l] = encode14(w.w1[l]);
    w2_u[l] = encode14(w.w2[l]);
    g1_u[l] = encode14(w.g1[l]);
    b1_u[l] = encode14(w.b1[l]);
    g2_u[l] = encode14(w.g2[l]);
    b2_u[l] = encode14(w.b2[l]);
  }

  const std::size_t m = toks.size();
  const std::size_t mh = m * kHidden;
  const std::size_t hh = static_cast<std::size_t>(kHidden) * kHidden;
  const std::size_t hv = static_cast<std::size_t>(kHidden) * kVocab;
  const std::size_t mv = m * kVocab;

  std::vector<std::uint64_t> e2e_ns, online_ns, offline_ns;
  std::uint64_t online_bytes = 0;
  std::int64_t max_err_ulp = 0;
  std::size_t matched = 0, total = 0;

  const char* security = nullptr;
  {
    sharea::ops::LnFusedParams params{kBatch, kHidden, kHidden};
    SecureLayerNormFused probe(params, "ot");
    if (probe.meta() == nullptr) {
      return false;
    }
    security = sharea::bench::security_level_str(probe.meta()->security);
  }

  for (unsigned iter = 0; iter < warmup + iterations; ++iter) {
    std::fprintf(stderr, "bench_bert: iter %u/%u (dealer gen + chain) ...\n", iter + 1,
                 warmup + iterations);
    SimPair sim(kScale);

    // ---- 物料账单（逐 kernel 实际 acquire 记账；dealer 生成不计时延）----
    // embedding：M 份（每 token 1 份 rmask + 2 份 triple_matmul）。
    for (std::size_t ti = 0; ti < m; ++ti) {
      auto dealer_prg = sharea::test::sim::make_dealer_prg();
      auto pair =
          sharea::ops::backends::make_embedding_material_pair(dealer_prg, kVocab);
      pair.first.type = sharea::ops::backends::embedding_rmask_material_type();
      pair.second.type = sharea::ops::backends::embedding_rmask_material_type();
      sim.mat0().put(std::move(pair.first));
      sim.mat1().put(std::move(pair.second));
    }
    sim.dealer_put_triple_matmul(2 * m, 1, kVocab, kHidden);
    // 每层：ln_fused1 + ln_fused2（各照 ln_fused_ot.h 头注账单）+ gelu
    //（gelu_ot.h 账单，n=MH）+ 层间截 6 位（trunc(1, MH, 6)——scale 20->14）。
    for (std::uint32_t l = 0; l < kLayers; ++l) {
      for (int f = 0; f < 2; ++f) {  // ln_fused1 / ln_fused2
        sim.dealer_put_triple_matmul(1, kBatch, kHidden, kHidden);
        sim.dealer_put_triples(3 * kBatch, kHidden);
        sim.dealer_put_triples(kBatch, 31);
        sim.dealer_put_trunc(kBatch, kHidden, kScale);
        sim.dealer_put_trunc(11 * kBatch, 1, kScale);
        sim.dealer_put_trunc(2 * kBatch, kHidden, kScale);
        sim.dealer_put_trunc(11 * kBatch, 1, 28);
        sim.dealer_put_trunc(10 * kBatch, 1, 1);
      }
      // gelu（n = M*H；gelu_ot.h 账单）。
      sim.dealer_put_triples(14, mh);
      sim.dealer_put_trunc(1, mh, 14);
      sim.dealer_put_trunc(14, mh, 20);
      sim.dealer_put_trunc(1, mh, 1);
      // 层间截 6 位（scale 20 -> 14）。
      sim.dealer_put_trunc(1, mh, 6);
    }
    // final matmul + 截 14 位（raw 2s -> s）。
    sim.dealer_put_triple_matmul(1, kBatch, kHidden, kVocab);
    sim.dealer_put_trunc(1, mv, 14);

    // ---- kernels 构造 ----
    SecureEmbedding emb(kVocab, kHidden, "ot");
    std::vector<SecureLayerNormFused> lnf1, lnf2;
    std::vector<SecureGELU> gelus;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
      sharea::ops::LnFusedParams p{kBatch, kHidden, kHidden};
      lnf1.emplace_back(p, "ot");
      lnf2.emplace_back(p, "ot");
      gelus.emplace_back(static_cast<std::uint32_t>(mh), "ot");
    }
    SecureMatMul mmout({kBatch, kHidden, kVocab}, "ot");
    if (emb.meta() == nullptr || mmout.meta() == nullptr) {
      return false;
    }
    for (std::uint32_t l = 0; l < kLayers; ++l) {
      if (lnf1[l].meta() == nullptr || lnf2[l].meta() == nullptr ||
          gelus[l].meta() == nullptr) {
        return false;
      }
    }

    // ---- 离线阶段（各 kernel.offline 双方；dealer 物料已入池不计入）----
    // offline 双线程并行（交互协议编排铁律——后端 offline 若为交互序，
    // 顺序单线程调用交叉死锁；批次 3 实证，与 bench_matmul 同修）。
    const auto t0 = sharea::bench::SteadyClock::now();
    {
      std::atomic<bool> ok{true};
      auto run_off = [&](sharea::PartyCtx& ctx) {
        if (emb.offline(ctx).is_err()) {
          ok.store(false);
          return;
        }
        for (std::uint32_t l = 0; l < kLayers && ok.load(); ++l) {
          if (lnf1[l].offline(ctx).is_err() || lnf2[l].offline(ctx).is_err() ||
              gelus[l].offline(ctx).is_err()) {
            ok.store(false);
            return;
          }
        }
        if (mmout.offline(ctx).is_err()) {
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
    const auto t2 = sharea::bench::SteadyClock::now();

    // ---- 在线阶段：全链双方 lambda（结果解包全手动——SCL_TRY 多次用需
    // uniquify，照 ops_test mini 链模式手动解包）----
    // embedding：M 次 online（壳契约单 token；每 token 消耗 1 份 rmask +
    // 2 份 triple_matmul 物料——账单按 M 份入池，见上物料段）。
    std::vector<Share> o0, o1;
    auto chain0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      // embedding：M 次 embedding（逐 token；聚合到 x[M,H]）。
      // 物料：每 token rmask 1 + triple_matmul 2——上方已入 1 份 rmask +
      // 2 份 triple_matmul（全表单次）；逐 token 聚合改由一次调用 M 份
      // 物料支撑：为物料账单准确，此处逐 token 各自构造临时 SecureEmbedding
      // 复用同一壳对象（壳 online 可重复调用——每次消耗一份离线物料）。
      // M 次 online 消耗 M 份 rmask + 2M 份 triple_matmul——物料按此入池。
      SecretVec agg0(mh, 0);
      for (std::size_t ti = 0; ti < m; ++ti) {
        std::vector<InputArg> args;
        if (ctx.is_server()) {
          SecretVec xz(1);
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(xz)))));
          args.push_back(
              InputArg::from_plain(InputKind::kLocalPlain, emb_u.data(),
                                   static_cast<std::size_t>(kVocab) * kHidden));
        } else {
          args.push_back(InputArg::from_plain(InputKind::kLocalPlain, &toks[ti], 1));
          SecretVec tz(static_cast<std::size_t>(kVocab) * kHidden);
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(tz)))));
        }
        auto r = emb.online(ctx, std::move(args));
        if (r.is_err()) {
          return Result<std::vector<Share>>::err(r.error());
        }
        // 聚合（份额环加——SCL_WRAPAROUND: 有意环运算）。
        for (std::size_t j = 0; j < kHidden; ++j) {
          agg0[ti * kHidden + j] = agg0[ti * kHidden + j] + r.value()[0][j];
        }
      }
      Share cur{AdditiveShareZ64Plain{SecretVec(agg0)}};

      // 层链 x2。
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        // ln_fused1（x·W1 -> LN；W/g/b server 明文 / client 零份额）。
        {
          std::vector<InputArg> args;
          args.push_back(InputArg::from_share(
              Share(AdditiveShareZ64Plain(SecretVec(cur.as_z64_plain().value().payload())))));
          if (ctx.is_server()) {
            args.push_back(InputArg::from_plain(InputKind::kLocalPlain, w1_u[l].data(),
                                                hh));
            args.push_back(
                InputArg::from_plain(InputKind::kLocalPlain, g1_u[l].data(), kHidden));
            args.push_back(
                InputArg::from_plain(InputKind::kLocalPlain, b1_u[l].data(), kHidden));
          } else {
            SecretVec wz(hh), gz(kHidden), bz(kHidden);
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
          }
          auto r = lnf1[l].online(ctx, std::move(args));
          if (r.is_err()) {
            return Result<std::vector<Share>>::err(r.error());
          }
          cur = std::move(std::move(r).value()[0]);
        }
        // gelu（n=MH；输出 scale 20）。
        {
          std::vector<InputArg> args;
          args.push_back(InputArg::from_share(
              Share(AdditiveShareZ64Plain(SecretVec(cur.as_z64_plain().value().payload())))));
          auto r = gelus[l].online(ctx, std::move(args));
          if (r.is_err()) {
            return Result<std::vector<Share>>::err(r.error());
          }
          cur = std::move(std::move(r).value()[0]);
        }
        // 截 6 位（scale 20 -> 14；trunc_share——公开值处理在协议内部）。
        {
          auto c = cur.as_z64_plain();
          if (c.is_err()) {
            return Result<std::vector<Share>>::err(c.error());
          }
          auto tr = sharea::share::trunc_share(c.value(), 6, ctx.party(), ctx.pool());
          if (tr.is_err()) {
            return Result<std::vector<Share>>::err(tr.error());
          }
          cur = Share(std::move(tr.value()));
        }
        // ln_fused2（同 ln_fused1 形态，W2/g2/b2）。
        {
          std::vector<InputArg> args;
          args.push_back(InputArg::from_share(
              Share(AdditiveShareZ64Plain(SecretVec(cur.as_z64_plain().value().payload())))));
          if (ctx.is_server()) {
            args.push_back(InputArg::from_plain(InputKind::kLocalPlain, w2_u[l].data(),
                                                hh));
            args.push_back(
                InputArg::from_plain(InputKind::kLocalPlain, g2_u[l].data(), kHidden));
            args.push_back(
                InputArg::from_plain(InputKind::kLocalPlain, b2_u[l].data(), kHidden));
          } else {
            SecretVec wz(hh), gz(kHidden), bz(kHidden);
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
          }
          auto r = lnf2[l].online(ctx, std::move(args));
          if (r.is_err()) {
            return Result<std::vector<Share>>::err(r.error());
          }
          cur = std::move(std::move(r).value()[0]);
        }
      }

      // final matmul（x[M,H] · W_out[H,V]；W server kLocalPlain / client 零）。
      {
        std::vector<InputArg> args;
        args.push_back(InputArg::from_share(
            Share(AdditiveShareZ64Plain(SecretVec(cur.as_z64_plain().value().payload())))));
        if (ctx.is_server()) {
          args.push_back(
              InputArg::from_plain(InputKind::kLocalPlain, wout_u.data(), hv));
        } else {
          SecretVec wz(hv);
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
        }
        auto r = mmout.online(ctx, std::move(args));
        if (r.is_err()) {
          return Result<std::vector<Share>>::err(r.error());
        }
        cur = std::move(std::move(r).value()[0]);  // raw 2s 份额
      }
      // 截 14 位（raw 2s -> s；trunc_share）。
      {
        auto c = cur.as_z64_plain();
        if (c.is_err()) {
          return Result<std::vector<Share>>::err(c.error());
        }
        auto tr = sharea::share::trunc_share(c.value(), 14, ctx.party(), ctx.pool());
        if (tr.is_err()) {
          return Result<std::vector<Share>>::err(tr.error());
        }
        cur = Share(std::move(tr.value()));
      }
      return Result<std::vector<Share>>::ok([&] {
        std::vector<Share> out;
        out.emplace_back(std::move(cur));
        return out;
      }());
    };
    auto chain1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      // 与 chain0 同构展开（双方对称；角色分支经 ctx.is_server() 对偶）。
      SecretVec agg1(mh, 0);
      for (std::size_t ti = 0; ti < m; ++ti) {
        std::vector<InputArg> args;
        if (ctx.is_server()) {
          SecretVec xz(1);
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(xz)))));
          args.push_back(
              InputArg::from_plain(InputKind::kLocalPlain, emb_u.data(),
                                   static_cast<std::size_t>(kVocab) * kHidden));
        } else {
          args.push_back(InputArg::from_plain(InputKind::kLocalPlain, &toks[ti], 1));
          SecretVec tz(static_cast<std::size_t>(kVocab) * kHidden);
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(tz)))));
        }
        auto r = emb.online(ctx, std::move(args));
        if (r.is_err()) {
          return Result<std::vector<Share>>::err(r.error());
        }
        for (std::size_t j = 0; j < kHidden; ++j) {
          agg1[ti * kHidden + j] = agg1[ti * kHidden + j] + r.value()[0][j];
        }
      }
      Share cur{AdditiveShareZ64Plain{SecretVec(agg1)}};

      for (std::uint32_t l = 0; l < kLayers; ++l) {
        {
          std::vector<InputArg> args;
          args.push_back(InputArg::from_share(
              Share(AdditiveShareZ64Plain(SecretVec(cur.as_z64_plain().value().payload())))));
          if (ctx.is_server()) {
            args.push_back(InputArg::from_plain(InputKind::kLocalPlain, w1_u[l].data(),
                                                hh));
            args.push_back(
                InputArg::from_plain(InputKind::kLocalPlain, g1_u[l].data(), kHidden));
            args.push_back(
                InputArg::from_plain(InputKind::kLocalPlain, b1_u[l].data(), kHidden));
          } else {
            SecretVec wz(hh), gz(kHidden), bz(kHidden);
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
          }
          auto r = lnf1[l].online(ctx, std::move(args));
          if (r.is_err()) {
            return Result<std::vector<Share>>::err(r.error());
          }
          cur = std::move(std::move(r).value()[0]);
        }
        {
          std::vector<InputArg> args;
          args.push_back(InputArg::from_share(
              Share(AdditiveShareZ64Plain(SecretVec(cur.as_z64_plain().value().payload())))));
          auto r = gelus[l].online(ctx, std::move(args));
          if (r.is_err()) {
            return Result<std::vector<Share>>::err(r.error());
          }
          cur = std::move(std::move(r).value()[0]);
        }
        {
          auto c = cur.as_z64_plain();
          if (c.is_err()) {
            return Result<std::vector<Share>>::err(c.error());
          }
          auto tr = sharea::share::trunc_share(c.value(), 6, ctx.party(), ctx.pool());
          if (tr.is_err()) {
            return Result<std::vector<Share>>::err(tr.error());
          }
          cur = Share(std::move(tr.value()));
        }
        {
          std::vector<InputArg> args;
          args.push_back(InputArg::from_share(
              Share(AdditiveShareZ64Plain(SecretVec(cur.as_z64_plain().value().payload())))));
          if (ctx.is_server()) {
            args.push_back(InputArg::from_plain(InputKind::kLocalPlain, w2_u[l].data(),
                                                hh));
            args.push_back(
                InputArg::from_plain(InputKind::kLocalPlain, g2_u[l].data(), kHidden));
            args.push_back(
                InputArg::from_plain(InputKind::kLocalPlain, b2_u[l].data(), kHidden));
          } else {
            SecretVec wz(hh), gz(kHidden), bz(kHidden);
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
            args.push_back(
                InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
          }
          auto r = lnf2[l].online(ctx, std::move(args));
          if (r.is_err()) {
            return Result<std::vector<Share>>::err(r.error());
          }
          cur = std::move(std::move(r).value()[0]);
        }
      }

      {
        std::vector<InputArg> args;
        args.push_back(InputArg::from_share(
            Share(AdditiveShareZ64Plain(SecretVec(cur.as_z64_plain().value().payload())))));
        if (ctx.is_server()) {
          args.push_back(
              InputArg::from_plain(InputKind::kLocalPlain, wout_u.data(), hv));
        } else {
          SecretVec wz(hv);
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
        }
        auto r = mmout.online(ctx, std::move(args));
        if (r.is_err()) {
          return Result<std::vector<Share>>::err(r.error());
        }
        cur = std::move(std::move(r).value()[0]);
      }
      {
        auto c = cur.as_z64_plain();
        if (c.is_err()) {
          return Result<std::vector<Share>>::err(c.error());
        }
        auto tr = sharea::share::trunc_share(c.value(), 14, ctx.party(), ctx.pool());
        if (tr.is_err()) {
          return Result<std::vector<Share>>::err(tr.error());
        }
        cur = Share(std::move(tr.value()));
      }
      return Result<std::vector<Share>>::ok([&] {
        std::vector<Share> out;
        out.emplace_back(std::move(cur));
        return out;
      }());
    };

    sharea::test::sim::run_pair_collect(&o0, &o1, sim.ctx0(), sim.ctx1(), chain0,
                                        chain1);
    const auto t3 = sharea::bench::SteadyClock::now();

    if (iter >= warmup) {
      offline_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
      online_ns.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count()));
      e2e_ns.push_back(offline_ns.back() + online_ns.back());
      const sharea::bench::ChannelCounters d = sharea::bench::channel_delta(
          sim.channel0(), sim.channel1(), sharea::bench::ChannelCounters{});
      online_bytes = d.sent;
    }

    // 精度对拍（每迭代）：logits scale 14。
    if (o0.empty() || o1.empty() || o0[0].size() != mv) {
      return false;
    }
    for (std::size_t i = 0; i < mv; ++i) {
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::int64_t g = to_signed(o0[0][i] + o1[0][i]);
      const std::int64_t expect =
          static_cast<std::int64_t>(std::llround(ref[i] * 16384.0));
      const std::int64_t diff = g > expect ? g - expect : expect - g;
      if (diff > max_err_ulp) {
        max_err_ulp = diff;
      }
      if (diff <= static_cast<std::int64_t>(kTolUlp)) {
        ++matched;
      }
      ++total;
    }
  }

  rec->op = "bert-mini";
  rec->backend = "ot";
  rec->shape_str = "bert-mini L" + std::to_string(kLayers) + " H" +
                   std::to_string(kHidden) + " V" + std::to_string(kVocab) + " M" +
                   std::to_string(kBatch);
  rec->iterations = iterations;
  rec->e2e_ns = sharea::bench::median_of(e2e_ns);
  rec->online_ns = sharea::bench::median_of(online_ns);
  rec->offline_ns = sharea::bench::median_of(offline_ns);
  rec->online_bytes = online_bytes;
  rec->offline_bytes = 0;  // M1 dealer 模式（SCHEMA.md §4-4）
  rec->security_level = security;
  rec->accuracy_kind = "within-tolerance";
  rec->max_abs_err = static_cast<std::uint64_t>(max_err_ulp < 0 ? 0 : max_err_ulp);
  rec->match_rate = static_cast<double>(matched) / static_cast<double>(total);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const char* host = (argc > 1) ? argv[1] : "unknown-host";
  const char* fmt = (argc > 2) ? argv[2] : "both";
  // 网络设定（argv[3]，SCHEMA.md v1.1）：lan | wan-shaped（同 bench_matmul）。
  const char* network = (argc > 3) ? argv[3] : "lan";
  sharea::bench::set_host(host);
  sharea::bench::set_network(network);
  const unsigned warmup = 1;
  const unsigned iterations = 5;

  sharea::bench::BenchRecord rec;
  if (!bench_bert(warmup, iterations, &rec)) {
    std::fprintf(stderr, "bench_bert: FAIL\n");
    return 1;
  }
  std::vector<sharea::bench::BenchRecord> records{std::move(rec)};

  if (std::string(fmt) != "csv") {
    std::fputs(sharea::bench::results_json("e2e", records).c_str(), stdout);
  }
  if (std::string(fmt) != "json") {
    std::fputs(sharea::bench::results_csv(records).c_str(), stdout);
  }
  return 0;
}
