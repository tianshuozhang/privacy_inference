// examples/bert_base/bert_base.cc —— BERT-base 端到端两方推理示例
// （development-plan.md §6.4-5；合成权重 BERT-mini，层链全 Transformer 化）
//
// ============ 降级声明（如实，PROGRESS 债务登记）============
// 1. 权重降级：NCS 无 HuggingFace 且外网封锁——本示例用 gen_data.py 固定种子
//    （20261202）生成的**合成 BERT-mini 权重**（非预训练）。对拍检验的是
//    两方仿真 vs 明文同链前向的数值一致性（对拍语义），非语言模型能力。
// 2. 形态缩小（如实声明，BERT-base 结构保留）：vocab=1000（真实 30522）、
//    hidden=768（BERT-base 同宽）、层数=2（真实 12）、tokens M=8、**单头
//    attention**（真实 12 头——多头的逐头切片/拼接归调用方，attention.h
//    头注"最小正确版"声明）。
// 3. attention 段已插入（B 档批 2：M3 定位收尾——原"无 attention/softmax 段"
//    降级声明划销；softmax 温度域限制见下"attention 档位"节，如实声明）。
//
// ============ 层链与 scale 链（任务书规格，逐字对齐）============
// 全链定点 scale 14（ctx.scale()）：
//   embedding（协议精确，输出 scale 14）
//   → 每层 [ln_fused1(x·W1, γ1, β1, prescale_bits=k1[l])（输出 scale 14；
//          预缩放已内建到后端阶段 2b——见"Goldschmidt 精度带预缩放"节）
//          → attention(x·Wq/Wk/Wv, prescale_bits=pa[l])（输出 scale 14——
//             attention.h scale 链：softmax_ot 输入/输出同域 14）
//          → ln_fused2(·W2, γ2, β2, prescale_bits=k2[l])（输出 scale 14）
//          → gelu（**输出 scale 20**——gelu_ot.h 头注步骤 5：G·2^20）
//          → **显式截断 6 位（scale 20 → 14）**——ln_fused 输入要求 scale 14，
//             中间必须截回（6.4-3 遗留验证点：链级截断路线）] × 2 层
//   → final matmul x·W_out（768×1000，raw scale 28）
//   → **显式截断 14 位（raw 2s → s）**（tests/ops_test.cc "mini 网络层链" 的
//      dealer_put_trunc + share::trunc_share 层截断路线——同一路线照抄）
//   → reveal logits（M×1000）→ /2^14 解码。
//
// ============ attention 段（B 档批 2：SecureAttention 编排壳插入）============
// 层链每层插入 attention 段：ln_fused1 → **attention** → ln_fused2 → gelu。
// softmax-ot Newton 收敛域 (−1, 0.8)（softmax_ot.h 头注）——Q·K^T/√d 的
// 值域由权重分布决定，**公开预缩放入域**（attention.h 头注"入域预缩放
// 推导"节：p 档位，S = QK^T/(√d·2^p)）。
// **语义声明（如实）**：softmax 无缩放不变性——p > 0 时 attention 段计算
// softmax(QK^T/(√d·2^p))V（温度 ×2^p，分布变平趋向 uniform），与标准
// attention softmax(QK^T/√d)V 有语义偏差；oracle 用**同一缩放语义**对拍
// （语义对拍口径）。合成权重 N(0,0.05) 的 QK^T/√d 值域 σ ≈ √d·0.05·1
// ≈ 1.4 超域 → p 档位公式（server 侧 W 明文预跑，bert_base prescale tier
// 同模式）：r = max|QK^T/√d|（明文预跑实测），
//   pa = max(0, ceil(log2(r/0.75)))（0.75 = 域上界 0.8 的裕量）。
// 预缩放的温度语义偏差是 softmax 域 (−1, 0.8) 的硬约束所致——标准温度域
// 扩展（softmax z0 重定标 ±3+ / A2B 归一化 z0）是 M4+ 债务（PROGRESS
// 登记；真实预训练权重域内不可用，如实声明）。
//
// ============ Goldschmidt 精度带预缩放（后端内建 + 自动档位）============
// ln_fused 的 1/σ Goldschmidt 迭代声明精度带 var ∈ [0.02, 2.9]（ln_fused_ot.h
// 头注逐字同源）；var ≥ 3 是**拒绝域**（z 变负、σ 符号翻转——实测垃圾输出）。
// 本链合成权重 N(0,0.05)·768 内维使 U = x·W 的逐行 var 实测超带。
// 修法（M3+ 债务任务 A 落地）：**ln_fused_ot bind 参数 prescale_bits = k 内建
// 预缩放**（后端阶段 2b：U 行份额截 k 位 = 预缩放 α = 2^-k，行 var 按 4^-k
// 落带；LN 缩放不变性 ⇒ 输出 y 实数值不变——替换本示例此前 5 处链级手动
// trunc 配平）。
// **自动档位公式（server 侧 W 明文可见——本 sim 单进程两方同算，真实部署
// 由 server 算 k 后作为公开参数下发 client（k 是公开值，无泄露））**：
// 明文同链前向预跑得每处逐行 var ∈ [var_lo, var_hi]，档位
//   k = max(0, ceil(log4(var_hi / 2.9)))（带上界落带），并断言
//   var_lo / 4^k ≥ 0.02（带下界不脱带——var 跨度 > 4^7.2 时单档失效，
//   需 A2B 归一化 z0 路线，本合成权重域内不触发）。
//
// 截断 API 选库内 sanctioned 路线：share/truncation.h 的 trunc_share
//   （share::share::truncation 概率截断 + 受限域 mask，online 1 轮；
//   物料 dealer_put_trunc 入池——tests 与 examples 的既有惯例。
//   deterministic_truncation 的 edBits 路线零误差但通信 64×，示例选概率
//   截断（headroom 域内精确，truncation.h 正确性注记））。
//
// ============ 输入形态（2.2.2 协议核模式照抄）============
// - W/γ/β/Wq/Wk/Wv 走 **server kLocalPlain + client 零份额占位**（tests/
//   transformer_test.cc run_ln_fused 的 make_args 模式）；final matmul 的
//   W_out 同式。
// - embedding：server 持 T（kLocalPlain）+ x 零份额占位；client 持 token id
//   （kLocalPlain 标量）+ T 零份额占位（run_embedding 同款角色对偶形态）。
// - 逐 token 一次 embedding online（协议单 token 语义——8 token = 8 次 online，
//   物料 ×8）。
//
// ============ 物料账单（实际 acquire 口径，逐次 online）============
// - embedding ×8 次：rmask(rows=1000) ×1/次 + triple_matmul(1,1000,768) ×2/次
//   → 共 rmask ×8 + triple_matmul ×16；
// - ln_fused（每处，M=8,K=768,N=768）：triple_matmul(1,M,K,N) ×1 +
//   triples(3M,N) + triples(M,31) + trunc(M,N,14) + trunc(11M,1,14) +
//   trunc(2M,N,14) + trunc(11M,1,28) + trunc(10M,1,1)（ln_fused_ot.h 账单）
//   → 全链 4 处（每层 2 处 × 2 层）；
//   · 预缩放内建物料（prescale_bits = k > 0 处追加）：trunc(M, N, k) ×1/处
//     （后端阶段 2b 逐行消费；k 值 = 自动档位——见头注预缩放节）；
// - attention（每处，M=8, D=768, p=pa[l]——attention.h 账单）：
//   triple_matmul(M,D,D) ×3 + triple_matmul(M,D,M) ×1 + triple_matmul(M,M,D) ×1
//   + softmax 逐 token ×M（triple(17,M) + trunc(8,M,14) + trunc(8,M,26) +
//   trunc(1,M,38) 各 ×M 次）+ trunc(M·D,14) ×4 + trunc(M·M,28) ×1
//   → 2 层 ×2；
// - gelu（ne=6144）：triples(14,ne) + trunc(1,ne,14) + trunc(14,ne,20) +
//   trunc(1,ne,1)（gelu_ot.h 账单）→ 2 层 ×2；
// - 链级截断（gelu 后截 6 位：scale 20→14，×2 每层 1 处，trunc(1, ne, 6)
//   物料 + 1 轮 online）；
// - final matmul：triple_matmul(1, 8, 768, 1000) ×1 + trunc(1, M*1000, 14) ×1。
//
// ============ 容差预算推导（逐算子头注预算的链式累加）============
// - embedding：协议精确（无预算贡献，仅定点编码 2^-15）；
// - ln_fused：Goldschmidt 近似 + 截断噪声，头注预算 2^-6 = 0.015625/元素
//   （var 落精度带 [0.02, 2.9] 前提——prescale_bits 自动档位保证）；
// - attention：softmax Newton 2^-6/token + 4 处 trunc 2^-15 + ·V 段定点
//   舍入（Σ_M z·V ~ 2^-11）——头注预算 2^-5/元素（transformer_test
//   attention 组同口径）；
// - gelu：Chebyshev 拟合 + 定点管线，头注预算 2^-6/元素；
// - 层间放大：合成权重 N(0,0.05)，768 内维 → 每层激活 O(1)（LN 归一方差，
//   增益 ~1.4——层误差按 ~O(1) 增益线性传播，不指数放大）；
// - 全链 4 处 ln_fused + 2 处 attention + 2 处 gelu = 8 个带预算算子 +
//   链级截断（gelu 截 6 位 ×2 + 预缩放截断量化噪声 ×4 处 + attention 的
//   softmax 域截断 ×2）+ 终投影定点舍入（2^-15 · 768 内积累积 ~2^-4 保守）。
//   预算：8 × 2^-6 × 层增益 1.4 ≈ 0.175，加终段 ≈ 0.2 → **声明容差
//   0.30**（预算 2^-6 链式累加 + 放大裕量；实测 max err 见输出，须在容差内）。
//
// ============ 明文 oracle（同权重 float64 同链前向）============
// 同一批合成权重（data/ 二进制加载的 float64 原值），LN/GELU/attention 取
// 数学定义（LN：μ/var/σ = sqrt(var)；GELU：tanh 近似式；attention：
// softmax(QK^T/(√d·2^pa))V——**同一缩放语义**（p 档位温度如实入 oracle，
// 语义对拍口径，见"attention 段"节））逐层前向 → logits 对拍（max abs err
// vs 容差）。
//
// 输出（§4.8：只含公开元数据——shape/误差/时延/通信量；无秘密）。
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"
#include "ops/transformer/attention.h"
#include "ops/transformer/embedding.h"
#include "ops/transformer/gelu.h"
#include "ops/transformer/ln_fused.h"
#include "ops/matmul/matmul.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/truncation.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现链接锚（tests/transformer_test.cc 同模式：静态库未引用 TU 掏空注册表）。
#include "ops/backends/ot/embedding_ot.h"
#include "ops/backends/ot/gelu_ot.h"
#include "ops/backends/ot/ln_fused_ot.h"
#include "ops/backends/ot/matmul_ot.h"
#include "ops/backends/ot/softmax_ot.h"

using namespace sharea;
using sharea::ops::SecureAttention;
using sharea::ops::SecureEmbedding;
using sharea::ops::SecureGELU;
using sharea::ops::SecureLayerNormFused;
using sharea::ops::SecureMatMul;
using sharea::test::sim::SimPair;

namespace {

// ---- 常量（与 gen_data.py 严格一致）----
constexpr unsigned kScale = 14;
constexpr std::uint32_t kVocab = 1000;
constexpr std::uint32_t kHidden = 768;
constexpr std::uint32_t kNumLayers = 2;
constexpr std::uint32_t kTokens = 8;
constexpr std::size_t kNe = static_cast<std::size_t>(kTokens) * kHidden;  // 6144
constexpr double kTolerance = 0.30;  // 容差预算推导见文件头

[[maybe_unused]] const volatile bool scl_tu_anchor_embedding_ot = [] {
  sharea::ops::backends::EmbeddingOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_gelu_ot = [] {
  sharea::ops::backends::GeluOtBackend probe;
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
[[maybe_unused]] const volatile bool scl_tu_anchor_softmax_ot = [] {
  sharea::ops::backends::SoftmaxOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

// ---- 数据（gen_data.py 产物的 float64 原值 + 定点编码）----
struct BertData {
  std::vector<double> embed;         // vocab×hidden 行主序
  std::vector<std::uint64_t> tokens; // 8 token ids
  // 每层 [w1, wq, wk, wv, w2, g1, b1, g2, b2]
  std::vector<std::vector<double>> w1, wq, wk, wv, w2, g1, b1, g2, b2;
  std::vector<double> w_out;  // hidden×vocab
};

bool load_f64(const std::string& path, std::size_t n, std::vector<double>* out) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    return false;
  }
  out->resize(n);
  const bool ok = std::fread(out->data(), 8, n, f) == n;
  std::fclose(f);
  return ok;
}

bool load_data(const std::string& dir, BertData* d) {
  const std::size_t hh = static_cast<std::size_t>(kHidden) * kHidden;
  if (!load_f64(dir + "/embed.bin", static_cast<std::size_t>(kVocab) * kHidden,
                &d->embed)) {
    return false;
  }
  // tokens：uint64 little-endian ×8。
  {
    std::FILE* f = std::fopen((dir + "/tokens.bin").c_str(), "rb");
    if (f == nullptr) {
      return false;
    }
    d->tokens.resize(kTokens);
    const bool ok = std::fread(d->tokens.data(), 8, kTokens, f) == kTokens;
    std::fclose(f);
    if (!ok) {
      return false;
    }
  }
  d->w1.resize(kNumLayers);
  d->wq.resize(kNumLayers);
  d->wk.resize(kNumLayers);
  d->wv.resize(kNumLayers);
  d->w2.resize(kNumLayers);
  d->g1.resize(kNumLayers);
  d->b1.resize(kNumLayers);
  d->g2.resize(kNumLayers);
  d->b2.resize(kNumLayers);
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    const std::string ls = std::to_string(l);
    if (!load_f64(dir + "/l" + ls + "_w1.bin", hh, &d->w1[l]) ||
        !load_f64(dir + "/l" + ls + "_wq.bin", hh, &d->wq[l]) ||
        !load_f64(dir + "/l" + ls + "_wk.bin", hh, &d->wk[l]) ||
        !load_f64(dir + "/l" + ls + "_wv.bin", hh, &d->wv[l]) ||
        !load_f64(dir + "/l" + ls + "_w2.bin", hh, &d->w2[l]) ||
        !load_f64(dir + "/l" + ls + "_g1.bin", kHidden, &d->g1[l]) ||
        !load_f64(dir + "/l" + ls + "_b1.bin", kHidden, &d->b1[l]) ||
        !load_f64(dir + "/l" + ls + "_g2.bin", kHidden, &d->g2[l]) ||
        !load_f64(dir + "/l" + ls + "_b2.bin", kHidden, &d->b2[l])) {
      return false;
    }
  }
  return load_f64(dir + "/w_out.bin",
                  static_cast<std::size_t>(kHidden) * kVocab, &d->w_out);
}

// 定点编码（float64 → uint64 环值；headroom：|x| O(1) ≪ 2^62）。
std::vector<std::uint64_t> encode_f64(const std::vector<double>& v) {
  std::vector<std::uint64_t> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    out[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(v[i] * 16384.0)));
  }
  return out;
}

// ---- 明文 oracle（float64 同链前向；LN/GELU 数学定义）----

std::vector<double> gelu_ref(const std::vector<double>& x) {
  const double kSqrt2Pi = 0.7978845608028654;
  const double kC3 = 0.044715;
  std::vector<double> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double u = kSqrt2Pi * (x[i] + kC3 * x[i] * x[i] * x[i]);
    y[i] = 0.5 * x[i] * (1.0 + std::tanh(u));
  }
  return y;
}

// 逐行 LayerNorm（oracle 数学定义；行 = M 维向量的 N 特征归一）。
std::vector<double> ln_ref(const std::vector<double>& x,  // M×N 行主序
                           const std::vector<double>& gamma,
                           const std::vector<double>& beta, std::uint32_t M,
                           std::uint32_t N) {
  std::vector<double> y(static_cast<std::size_t>(M) * N);
  for (std::uint32_t i = 0; i < M; ++i) {
    double mu = 0.0;
    for (std::uint32_t j = 0; j < N; ++j) {
      mu += x[static_cast<std::size_t>(i) * N + j];
    }
    mu /= static_cast<double>(N);
    double var = 0.0;
    for (std::uint32_t j = 0; j < N; ++j) {
      const double v = x[static_cast<std::size_t>(i) * N + j] - mu;
      var += v * v;
    }
    var /= static_cast<double>(N);
    const double inv_sigma = 1.0 / std::sqrt(var);
    for (std::uint32_t j = 0; j < N; ++j) {
      y[static_cast<std::size_t>(i) * N + j] =
          (x[static_cast<std::size_t>(i) * N + j] - mu) * inv_sigma * gamma[j] +
          beta[j];
    }
  }
  return y;
}

// 明文 matmul（A M×K · B K×N，行主序）。
std::vector<double> mat_ref(const std::vector<double>& a,
                            const std::vector<double>& b, std::uint32_t M,
                            std::uint32_t K, std::uint32_t N) {
  std::vector<double> y(static_cast<std::size_t>(M) * N, 0.0);
  for (std::uint32_t i = 0; i < M; ++i) {
    for (std::uint32_t j = 0; j < N; ++j) {
      double acc = 0.0;
      for (std::uint32_t t = 0; t < K; ++t) {
        acc += a[static_cast<std::size_t>(i) * K + t] *
               b[static_cast<std::size_t>(t) * N + j];
      }
      y[static_cast<std::size_t>(i) * N + j] = acc;
    }
  }
  return y;
}

// Attention oracle（明文；**同一缩放语义**——softmax(QK^T/(√d·2^p))V，
// p 档位如实入 oracle（语义对拍口径，文件头"attention 段"节））。
std::vector<double> attention_ref(const std::vector<double>& x,
                                  const std::vector<double>& wq,
                                  const std::vector<double>& wk,
                                  const std::vector<double>& wv,
                                  std::uint32_t M, std::uint32_t D, std::uint32_t p) {
  const std::size_t md = static_cast<std::size_t>(M) * D;
  auto proj = [&](const std::vector<double>& w) {
    return mat_ref(x, w, M, D, D);
  };
  const std::vector<double> q = proj(wq);
  const std::vector<double> k = proj(wk);
  const std::vector<double> v = proj(wv);
  const double temp = std::sqrt(static_cast<double>(D)) *
                      std::ldexp(1.0, static_cast<int>(p));
  std::vector<double> y(md, 0.0);
  for (std::uint32_t i = 0; i < M; ++i) {
    // S 行 = Q_i·K^T/temp → softmax → 加权 V。
    std::vector<double> s(M);
    for (std::uint32_t j = 0; j < M; ++j) {
      double acc = 0.0;
      for (std::uint32_t t = 0; t < D; ++t) {
        acc += q[static_cast<std::size_t>(i) * D + t] *
               k[static_cast<std::size_t>(j) * D + t];
      }
      s[j] = acc / temp;
    }
    double sum = 0.0;
    for (double sv : s) {
      sum += std::exp(sv);
    }
    for (std::uint32_t t = 0; t < M; ++t) {
      const double z = std::exp(s[t]) / sum;
      for (std::uint32_t j = 0; j < D; ++j) {
        y[static_cast<std::size_t>(i) * D + j] +=
            z * v[static_cast<std::size_t>(t) * D + j];
      }
    }
  }
  return y;
}

// 明文全链前向（同权重同拓扑；返回 logits M×vocab；per-layer 采样打印）。
std::vector<double> oracle_forward(const BertData& d,
                                   const std::vector<std::uint32_t>& pa) {
  // embedding：x0 = T[tokens]
  std::vector<double> x(static_cast<std::size_t>(kTokens) * kHidden);
  for (std::uint32_t i = 0; i < kTokens; ++i) {
    const std::size_t row = static_cast<std::size_t>(d.tokens[i]) * kHidden;
    for (std::uint32_t j = 0; j < kHidden; ++j) {
      x[static_cast<std::size_t>(i) * kHidden + j] = d.embed[row + j];
    }
  }
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    // ln_fused1(x·W1, γ1, β1)
    const std::vector<double> u1 = mat_ref(x, d.w1[l], kTokens, kHidden, kHidden);
    const std::vector<double> h1 = ln_ref(u1, d.g1[l], d.b1[l], kTokens, kHidden);
    // attention(h1·Wq/Wk/Wv, p=pa[l])（同一缩放语义 oracle——文件头声明）
    const std::vector<double> a =
        attention_ref(h1, d.wq[l], d.wk[l], d.wv[l], kTokens, kHidden, pa[l]);
    // ln_fused2(a·W2, γ2, β2)
    const std::vector<double> u2 = mat_ref(a, d.w2[l], kTokens, kHidden, kHidden);
    const std::vector<double> h2 = ln_ref(u2, d.g2[l], d.b2[l], kTokens, kHidden);
    // gelu
    x = gelu_ref(h2);
    std::printf("bert_base: [oracle] layer %u sample x[0][0..3] = "
                "%.4f %.4f %.4f %.4f\n",
                l, x[0], x[1], x[2], x[3]);
  }
  return mat_ref(x, d.w_out, kTokens, kHidden, kVocab);
}

// ---- 协议链 helper（份额级手动 Result 解包——SCL_TRY 多处用会撞名）----

// gelu 输出（scale 20）截 6 位回 scale 14（链级截断路线：trunc_share +
// dealer trunc(6) 物料——ops_test.cc mini 链同款调用方式）。
Result<AdditiveShareZ64Plain> trunc6(PartyCtx& ctx,
                                     AdditiveShareZ64Plain&& in) {
  auto t = sharea::share::trunc_share(in, 6, ctx.party(), ctx.pool());
  if (t.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(t.error());
  }
  return Result<AdditiveShareZ64Plain>::ok(std::move(t.value()));
}

// 份额拷贝（SecretVec 拷贝后 move 构造——Share::as_z64_plain 的拷贝路径
// 同款；链上 cur 原值保留给后续步骤）。
AdditiveShareZ64Plain clone_share(const AdditiveShareZ64Plain& s) {
  SecretVec copy(s.payload());
  return AdditiveShareZ64Plain(std::move(copy));
}

// ---- 档位计算（头注"Goldschmidt 精度带预缩放"+"attention 段"节）----
// 明文同链前向预跑：
//   - ln_fused 处：逐行 var ∈ [var_lo, var_hi]，档位
//     k = max(0, ceil(log4(var_hi/2.9)))（带上界落带）+ var_lo/4^k ≥ 0.02 断言；
//   - attention 处：r = max|QK^T/√d|（softmax 域上界 0.8 的裕量 0.75），档位
//     pa = max(0, ceil(log2(r/0.75)))（attention.h 头注入域预缩放推导）。
// 输出 ks1[l]/ks2[l]/pa[l] = 第 l 层 ln_fused1/ln_fused2/attention 的
// prescale_bits。（真实部署：server 侧 W 明文可见可同式算档，p/k 是公开值
// 可下发 client——本 sim 单进程两方同算一致性天然成立。）
bool compute_prescale_tiers(const BertData& d, std::vector<std::uint32_t>* ks1,
                            std::vector<std::uint32_t>* ks2,
                            std::vector<std::uint32_t>* pa) {
  ks1->assign(kNumLayers, 0);
  ks2->assign(kNumLayers, 0);
  pa->assign(kNumLayers, 0);
  // x0 = embedding 行（明文，oracle_forward 同式）。
  std::vector<double> x(static_cast<std::size_t>(kTokens) * kHidden);
  for (std::uint32_t i = 0; i < kTokens; ++i) {
    const std::size_t row = static_cast<std::size_t>(d.tokens[i]) * kHidden;
    for (std::uint32_t j = 0; j < kHidden; ++j) {
      x[static_cast<std::size_t>(i) * kHidden + j] = d.embed[row + j];
    }
  }
  const double kBandHi = 2.9;   // 精度带上界（ln_fused_ot.h 头注声明）
  const double kBandLo = 0.02;  // 精度带下界
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    // ln_fused1（x·W1）：var 档 → k1 → h1 = LN(u)。
    {
      const std::vector<double>& w = d.w1[l];
      const std::vector<double> u = mat_ref(x, w, kTokens, kHidden, kHidden);
      double var_lo = 1e300, var_hi = 0.0;
      for (std::uint32_t i = 0; i < kTokens; ++i) {
        double mu = 0.0;
        for (std::uint32_t j = 0; j < kHidden; ++j) {
          mu += u[static_cast<std::size_t>(i) * kHidden + j];
        }
        mu /= static_cast<double>(kHidden);
        double var = 0.0;
        for (std::uint32_t j = 0; j < kHidden; ++j) {
          const double v = u[static_cast<std::size_t>(i) * kHidden + j] - mu;
          var += v * v;
        }
        var /= static_cast<double>(kHidden);
        if (var < var_lo) {
          var_lo = var;
        }
        if (var > var_hi) {
          var_hi = var;
        }
      }
      std::uint32_t k = 0;
      if (var_hi > kBandHi) {
        double scaled = var_hi;
        while (scaled > kBandHi) {
          scaled /= 4.0;
          ++k;
        }
      }
      if (var_lo / std::pow(4.0, static_cast<double>(k)) < kBandLo) {
        std::fprintf(stderr,
                     "bert_base: prescale tier FAIL: var span too wide "
                     "(ln1 layer=%u var_lo=%.4f var_hi=%.4f k=%u)\n",
                     l, var_lo, var_hi, k);
        return false;
      }
      (*ks1)[l] = k;
      x = ln_ref(u, d.g1[l], d.b1[l], kTokens, kHidden);
    }
    // attention（x·Wq/Wk/Wv）：QK^T/√d 幅值档 → pa → 前向推 x = attn 输出。
    {
      const std::vector<double> q = mat_ref(x, d.wq[l], kTokens, kHidden, kHidden);
      const std::vector<double> k = mat_ref(x, d.wk[l], kTokens, kHidden, kHidden);
      const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(kHidden));
      double r_max = 0.0;
      for (std::uint32_t i = 0; i < kTokens; ++i) {
        for (std::uint32_t j = 0; j < kTokens; ++j) {
          double acc = 0.0;
          for (std::uint32_t t = 0; t < kHidden; ++t) {
            acc += q[static_cast<std::size_t>(i) * kHidden + t] *
                   k[static_cast<std::size_t>(j) * kHidden + t];
          }
          const double r = std::fabs(acc) * inv_sqrt_d;
          if (r > r_max) {
            r_max = r;
          }
        }
      }
      std::uint32_t p = 0;
      if (r_max > 0.75) {
        double scaled = r_max;
        while (scaled > 0.75) {
          scaled /= 2.0;
          ++p;
        }
      }
      (*pa)[l] = p;
      x = attention_ref(x, d.wq[l], d.wk[l], d.wv[l], kTokens, kHidden, p);
    }
    // ln_fused2（attn·W2）：var 档 → k2 → h2 = LN(u) → gelu 推 x。
    {
      const std::vector<double> u = mat_ref(x, d.w2[l], kTokens, kHidden, kHidden);
      double var_lo = 1e300, var_hi = 0.0;
      for (std::uint32_t i = 0; i < kTokens; ++i) {
        double mu = 0.0;
        for (std::uint32_t j = 0; j < kHidden; ++j) {
          mu += u[static_cast<std::size_t>(i) * kHidden + j];
        }
        mu /= static_cast<double>(kHidden);
        double var = 0.0;
        for (std::uint32_t j = 0; j < kHidden; ++j) {
          const double v = u[static_cast<std::size_t>(i) * kHidden + j] - mu;
          var += v * v;
        }
        var /= static_cast<double>(kHidden);
        if (var < var_lo) {
          var_lo = var;
        }
        if (var > var_hi) {
          var_hi = var;
        }
      }
      std::uint32_t k = 0;
      if (var_hi > kBandHi) {
        double scaled = var_hi;
        while (scaled > kBandHi) {
          scaled /= 4.0;
          ++k;
        }
      }
      if (var_lo / std::pow(4.0, static_cast<double>(k)) < kBandLo) {
        std::fprintf(stderr,
                     "bert_base: prescale tier FAIL: var span too wide "
                     "(ln2 layer=%u var_lo=%.4f var_hi=%.4f k=%u)\n",
                     l, var_lo, var_hi, k);
        return false;
      }
      (*ks2)[l] = k;
      const std::vector<double> h = ln_ref(u, d.g2[l], d.b2[l], kTokens, kHidden);
      x = gelu_ref(h);
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string data_dir = "data";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--data") == 0 && i + 1 < argc) {
      data_dir = argv[++i];
    } else {
      data_dir = argv[i];
    }
  }

  BertData d;
  if (!load_data(data_dir, &d)) {
    std::fprintf(stderr,
                 "bert_base: cannot load data from '%s'\n"
                 "  run: python3 examples/bert_base/gen_data.py\n",
                 data_dir.c_str());
    return 1;
  }

  // ---- 物料预备（dealer 入池；账单见文件头——实际 acquire 口径）----
  SimPair sim(kScale);

  // embedding ×8 token（每次 online：rmask ×1 + triple_matmul(1,1000,768) ×2）。
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    auto dealer_prg = sharea::test::sim::make_dealer_prg();
    auto pair = sharea::ops::backends::make_embedding_material_pair(dealer_prg,
                                                                    kVocab);
    pair.first.type = sharea::ops::backends::embedding_rmask_material_type();
    pair.second.type = sharea::ops::backends::embedding_rmask_material_type();
    sim.mat0().put(std::move(pair.first));
    sim.mat1().put(std::move(pair.second));
    sim.dealer_put_triple_matmul(2, 1, kVocab, kHidden);
  }

  // ---- 档位计算（头注预缩放节 + attention 段节：明文前向 var/r 档 → k/pa）----
  std::vector<std::uint32_t> ks1, ks2, pa;
  if (!compute_prescale_tiers(d, &ks1, &ks2, &pa)) {
    return 1;
  }
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    std::printf("bert_base: prescale tier layer %u: ln_fused1 k=%u, "
                "attention p=%u, ln_fused2 k=%u\n",
                l, ks1[l], pa[l], ks2[l]);
  }

  // ln_fused ×4 处（每层 2 处 × 2 层；M=8, K=768, N=768 的 ln_fused_ot 账单
  // + prescale_bits = k > 0 时追加 trunc(M, N, k)）。
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    for (int pos = 0; pos < 2; ++pos) {
      const std::uint32_t k = (pos == 0) ? ks1[l] : ks2[l];
      sim.dealer_put_triple_matmul(1, kTokens, kHidden, kHidden);
      sim.dealer_put_triples(3 * kTokens, kHidden);
      sim.dealer_put_triples(kTokens, 31);
      sim.dealer_put_trunc(kTokens, kHidden, kScale);
      sim.dealer_put_trunc(11 * kTokens, 1, kScale);
      sim.dealer_put_trunc(2 * kTokens, kHidden, kScale);
      sim.dealer_put_trunc(11 * kTokens, 1, 2 * kScale);
      sim.dealer_put_trunc(10 * kTokens, 1, 1);
      if (k > 0) {
        sim.dealer_put_trunc(kTokens, kHidden, k);
      }
    }
  }

  // attention ×2 层（M=8, D=768, p=pa[l] 的 attention.h 账单：
  // triple_matmul(M,D,D) ×3 + triple_matmul(M,D,M) ×1 + triple_matmul(M,M,D) ×1
  // + softmax 逐 token ×M（triple(17,M) + trunc(8,M,14) + trunc(8,M,26) +
  // trunc(1,M,38)）+ trunc(M·D,14) ×4 + trunc(M·M,28) ×1。p 档位不影响物料
  // 账单——p 吸收在公开常数 c_p 的量化中（attention.h 头注定点记账））。
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    sim.dealer_put_triple_matmul(3, kTokens, kHidden, kHidden);
    sim.dealer_put_triple_matmul(1, kTokens, kHidden, kTokens);
    sim.dealer_put_triple_matmul(1, kTokens, kTokens, kHidden);
    for (std::uint32_t tok = 0; tok < kTokens; ++tok) {
      sim.dealer_put_triples(17, kTokens);
      sim.dealer_put_trunc(8, kTokens, 14);
      sim.dealer_put_trunc(8, kTokens, 26);
      sim.dealer_put_trunc(1, kTokens, 38);
    }
    sim.dealer_put_trunc(4, kNe, kScale);
    sim.dealer_put_trunc(1, static_cast<std::size_t>(kTokens) * kTokens, 28);
  }

  // gelu ×2 层（ne = 6144 的 gelu_ot 账单）。
  for (int c = 0; c < 2; ++c) {
    sim.dealer_put_triples(14, kNe);
    sim.dealer_put_trunc(1, kNe, kScale);
    sim.dealer_put_trunc(14, kNe, 20);
    sim.dealer_put_trunc(1, kNe, 1);
    // gelu 后链级截断 6 位（scale 20 → 14）。
    sim.dealer_put_trunc(1, kNe, 6);
  }

  // final matmul：triple_matmul(1, 8, 768, 1000) + trunc(1, 8000, 14)。
  sim.dealer_put_triple_matmul(1, kTokens, kHidden, kVocab);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kTokens) * kVocab, kScale);

  // ---- 定点编码（server 明文消费形态：W/γ/β/Wq/Wk/Wv/T 的 uint64 环值）----
  const std::vector<std::uint64_t> t_u = encode_f64(d.embed);
  std::vector<std::vector<std::uint64_t>> w1_u(kNumLayers), wq_u(kNumLayers),
      wk_u(kNumLayers), wv_u(kNumLayers), w2_u(kNumLayers), g1_u(kNumLayers),
      b1_u(kNumLayers), g2_u(kNumLayers), b2_u(kNumLayers);
  for (std::uint32_t l = 0; l < kNumLayers; ++l) {
    w1_u[l] = encode_f64(d.w1[l]);
    wq_u[l] = encode_f64(d.wq[l]);
    wk_u[l] = encode_f64(d.wk[l]);
    wv_u[l] = encode_f64(d.wv[l]);
    w2_u[l] = encode_f64(d.w2[l]);
    g1_u[l] = encode_f64(d.g1[l]);
    b1_u[l] = encode_f64(d.b1[l]);
    g2_u[l] = encode_f64(d.g2[l]);
    b2_u[l] = encode_f64(d.b2[l]);
  }
  const std::vector<std::uint64_t> wout_u = encode_f64(d.w_out);

  // ---- 双方链执行 ----
  std::vector<Share> logits0, logits1;
  const auto t_start = std::chrono::steady_clock::now();

  auto chain = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    // ---- embedding：8 token，逐 token online（协议单 token 语义）----
    SecureEmbedding emb(kVocab, kHidden, "ot");
    if (emb.meta() == nullptr || emb.offline(ctx).is_err()) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInternal, "bert_base: embedding offline failed"});
    }
    SecretVec rows(static_cast<std::size_t>(kTokens) * kHidden);  // M×hidden
    for (std::uint32_t tok = 0; tok < kTokens; ++tok) {
      std::vector<InputArg> args;
      if (ctx.is_server()) {
        // server：x 零份额占位 + T 明文（run_embedding 同款角色对偶形态）。
        SecretVec xz(1);
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(xz)))));
        args.push_back(InputArg::from_plain(
            InputKind::kLocalPlain, t_u.data(),
            static_cast<std::size_t>(kVocab) * kHidden));
      } else {
        // client：token id 明文标量 + T 零份额占位。
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain,
                                            &d.tokens[tok], 1));
        SecretVec tz(static_cast<std::size_t>(kVocab) * kHidden);
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(tz)))));
      }
      auto y = emb.online(ctx, std::move(args));
      if (y.is_err()) {
        return Result<std::vector<Share>>::err(y.error());
      }
      auto ys = y.value()[0].as_z64_plain();
      if (ys.is_err()) {
        return Result<std::vector<Share>>::err(ys.error());
      }
      for (std::uint32_t j = 0; j < kHidden; ++j) {
        rows[static_cast<std::size_t>(tok) * kHidden + j] = ys.value()[j];
      }
    }
    AdditiveShareZ64Plain cur(std::move(rows));

    // ---- 每层：ln_fused1（内建预缩放 k1[l]）→ attention（p=pa[l]）→
    //      ln_fused2（内建预缩放 k2[l]）→ gelu → 截 6 位 ----
    // 预缩放已内建到后端阶段 2b（bind 参数 prescale_bits——头注预缩放节，
    // 替换此前 5 处链级手动 trunc 配平）。
    for (std::uint32_t l = 0; l < kNumLayers; ++l) {
      // ln_fused1(x·W1, γ1, β1)。
      {
        sharea::ops::LnFusedParams params{kTokens, kHidden, kHidden, ks1[l]};
        SecureLayerNormFused lnf(params, "ot");
        if (lnf.meta() == nullptr || lnf.offline(ctx).is_err()) {
          return Result<std::vector<Share>>::err(
              {SclErrorCode::kInternal, "bert_base: ln_fused1 offline failed"});
        }
        // 份额拷贝（SecretVec 拷贝路径——cur 原值留给后续链步）。
        auto cur_copy = clone_share(cur);
        std::vector<InputArg> args;
        args.push_back(InputArg::from_share(Share(std::move(cur_copy))));
        if (ctx.is_server()) {
          args.push_back(InputArg::from_plain(
              InputKind::kLocalPlain, w1_u[l].data(), w1_u[l].size()));
          args.push_back(InputArg::from_plain(InputKind::kLocalPlain,
                                              g1_u[l].data(), g1_u[l].size()));
          args.push_back(InputArg::from_plain(InputKind::kLocalPlain,
                                              b1_u[l].data(), b1_u[l].size()));
        } else {
          SecretVec wz(w1_u[l].size()), gz(kHidden), bz(kHidden);
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
        }
        auto y = lnf.online(ctx, std::move(args));
        if (y.is_err()) {
          return Result<std::vector<Share>>::err(y.error());
        }
        auto ys = y.value()[0].as_z64_plain();
        if (ys.is_err()) {
          return Result<std::vector<Share>>::err(ys.error());
        }
        cur = std::move(ys.value());
      }

      // attention(x·Wq/Wk/Wv, p=pa[l])（B 档批 2 插入段——文件头"attention 段"节：
      // softmax 域入域预缩放 p 档位 + 温度语义如实声明）。
      {
        sharea::ops::AttentionParams params{kTokens, kHidden, pa[l]};
        SecureAttention attn(params, "ot");
        if (!attn.valid() || attn.offline(ctx).is_err()) {
          return Result<std::vector<Share>>::err(
              {SclErrorCode::kInternal, "bert_base: attention offline failed"});
        }
        auto cur_copy = clone_share(cur);
        std::vector<InputArg> args;
        args.push_back(InputArg::from_share(Share(std::move(cur_copy))));
        if (ctx.is_server()) {
          args.push_back(InputArg::from_plain(
              InputKind::kLocalPlain, wq_u[l].data(), wq_u[l].size()));
          args.push_back(InputArg::from_plain(InputKind::kLocalPlain,
                                              wk_u[l].data(), wk_u[l].size()));
          args.push_back(InputArg::from_plain(InputKind::kLocalPlain,
                                              wv_u[l].data(), wv_u[l].size()));
        } else {
          SecretVec wz1(wq_u[l].size()), wz2(wk_u[l].size()),
              wz3(wv_u[l].size());
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz1)))));
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz2)))));
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz3)))));
        }
        auto y = attn.online(ctx, std::move(args));
        if (y.is_err()) {
          return Result<std::vector<Share>>::err(y.error());
        }
        auto ys = y.value()[0].as_z64_plain();
        if (ys.is_err()) {
          return Result<std::vector<Share>>::err(ys.error());
        }
        cur = std::move(ys.value());
      }

      // ln_fused2(x·W2, γ2, β2)（内建预缩放 k2[l]——后端阶段 2b）。
      {
        sharea::ops::LnFusedParams params{kTokens, kHidden, kHidden, ks2[l]};
        SecureLayerNormFused lnf(params, "ot");
        if (lnf.meta() == nullptr || lnf.offline(ctx).is_err()) {
          return Result<std::vector<Share>>::err(
              {SclErrorCode::kInternal, "bert_base: ln_fused2 offline failed"});
        }
        auto cur_copy = clone_share(cur);
        std::vector<InputArg> args;
        args.push_back(InputArg::from_share(Share(std::move(cur_copy))));
        if (ctx.is_server()) {
          args.push_back(InputArg::from_plain(
              InputKind::kLocalPlain, w2_u[l].data(), w2_u[l].size()));
          args.push_back(InputArg::from_plain(InputKind::kLocalPlain,
                                              g2_u[l].data(), g2_u[l].size()));
          args.push_back(InputArg::from_plain(InputKind::kLocalPlain,
                                              b2_u[l].data(), b2_u[l].size()));
        } else {
          SecretVec wz(w2_u[l].size()), gz(kHidden), bz(kHidden);
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
          args.push_back(
              InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
        }
        auto y = lnf.online(ctx, std::move(args));
        if (y.is_err()) {
          return Result<std::vector<Share>>::err(y.error());
        }
        auto ys = y.value()[0].as_z64_plain();
        if (ys.is_err()) {
          return Result<std::vector<Share>>::err(ys.error());
        }
        cur = std::move(ys.value());
      }

      // gelu（输出 scale 20——gelu_ot.h 步骤 5 声明）。
      {
        SecureGELU gelu(static_cast<std::uint32_t>(kNe), "ot");
        if (gelu.meta() == nullptr || gelu.offline(ctx).is_err()) {
          return Result<std::vector<Share>>::err(
              {SclErrorCode::kInternal, "bert_base: gelu offline failed"});
        }
        auto cur_copy = clone_share(cur);
        std::vector<InputArg> args;
        args.push_back(InputArg::from_share(Share(std::move(cur_copy))));
        auto y = gelu.online(ctx, std::move(args));
        if (y.is_err()) {
          return Result<std::vector<Share>>::err(y.error());
        }
        auto ys = y.value()[0].as_z64_plain();
        if (ys.is_err()) {
          return Result<std::vector<Share>>::err(ys.error());
        }
        cur = std::move(ys.value());
      }

      // 链级截断 6 位（scale 20 → 14；下轮 ln_fused1 输入契约）。
      {
        auto t6 = trunc6(ctx, std::move(cur));
        if (t6.is_err()) {
          return Result<std::vector<Share>>::err(t6.error());
        }
        cur = std::move(t6.value());
      }

      // l=1 后直达 final matmul（无层间手动预缩放——l1 ln_fused1 的预缩放
      // 已内建为其 bind 参数 ks1[1]）。
    }

    // ---- final matmul x·W_out（raw scale 28 → 截 14 → logits scale 14）----
    {
      SecureMatMul mm({kTokens, kHidden, kVocab}, "ot");
      if (mm.meta() == nullptr || mm.offline(ctx).is_err()) {
        return Result<std::vector<Share>>::err(
            {SclErrorCode::kInternal, "bert_base: final matmul offline failed"});
      }
      auto cur_copy = clone_share(cur);
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(cur_copy))));
      if (ctx.is_server()) {
        args.push_back(InputArg::from_plain(
            InputKind::kLocalPlain, wout_u.data(), wout_u.size()));
      } else {
        SecretVec wz(wout_u.size());
        args.push_back(
            InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
      }
      auto y = mm.online(ctx, std::move(args));
      if (y.is_err()) {
        return Result<std::vector<Share>>::err(y.error());
      }
      auto ys = y.value()[0].as_z64_plain();
      if (ys.is_err()) {
        return Result<std::vector<Share>>::err(ys.error());
      }
      auto t14 = sharea::share::trunc_share(ys.value(), kScale, ctx.party(),
                                            ctx.pool());
      if (t14.is_err()) {
        return Result<std::vector<Share>>::err(t14.error());
      }
      std::vector<Share> out;
      out.push_back(Share(std::move(t14.value())));
      return Result<std::vector<Share>>::ok(std::move(out));
    }
  };

  sharea::test::sim::run_pair_collect(&logits0, &logits1, sim.ctx0(),
                                      sim.ctx1(), chain, chain);
  const auto t_end = std::chrono::steady_clock::now();
  const std::uint64_t e2e_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start)
          .count());

  if (logits0.empty() || logits1.empty() ||
      logits0[0].size() != static_cast<std::size_t>(kTokens) * kVocab) {
    std::fprintf(stderr, "bert_base: FAIL: no logits\n");
    return 1;
  }

  // ---- 明文 oracle 对拍（同一缩放语义：attention p 档位入 oracle）----
  const std::vector<double> ref = oracle_forward(d, pa);
  const std::size_t n_logits = static_cast<std::size_t>(kTokens) * kVocab;

  double max_err = 0.0;
  std::size_t max_at = 0;
  for (std::size_t i = 0; i < n_logits; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t g = logits0[0][i] + logits1[0][i];
    // 补码符号解释（logits 可负）。
    const std::int64_t g_signed = [&] {
      if (g >= (std::uint64_t(1) << 63)) {
        return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
      }
      return static_cast<std::int64_t>(g);
    }();
    const double got = static_cast<double>(g_signed) / 16384.0;
    const double err = std::fabs(got - ref[i]);
    if (err > max_err) {
      max_err = err;
      max_at = i;
    }
  }

  const bool pass = max_err < kTolerance;
  std::printf("bert_base: logits M=%u x vocab=%u, max |err| = %.6f "
              "(tol %.4f, at flat idx %zu) -> %s\n",
              kTokens, kVocab, max_err, kTolerance, max_at,
              pass ? "PASS" : "FAIL");
  // 抽样打印（公开元数据——flat idx/token 0 与 max 点的协议 vs oracle 值）。
  {
    for (std::uint32_t j = 0; j < 4; ++j) {
      const std::size_t i = j;
      const std::uint64_t g = logits0[0][i] + logits1[0][i];  // SCL_WRAPAROUND
      const std::int64_t gs = static_cast<std::int64_t>(g);
      const double got = static_cast<double>(gs) / 16384.0;
      std::printf("bert_base: sample logits[0][%u] proto=%.6f oracle=%.6f\n",
                  j, got, ref[i]);
    }
  }
  std::printf("bert_base: sim e2e = %llu ns, comm = %llu bytes (both parties)\n",
              static_cast<unsigned long long>(e2e_ns),
              static_cast<unsigned long long>(sim.channel0().bytes_sent() +
                                              sim.channel1().bytes_sent()));
  std::printf("bert_base: NOTE synthetic weights (gen_data.py seed 20261202, "
              "NOT pretrained); vocab/layer scaled down; single-head attention "
              "with prescale temperature 2^p (softmax domain constraint, "
              "see header)\n");
  return pass ? 0 : 1;
}
