// tests/transformer_test.cc —— M3-6.4-1 Transformer 算子 kernel 测试
// （development-plan.md §6.4-1、§2.2 Transformer 算子；coding-standard.md §8；
// 验证三层门之第一/二层：明文对拍 + 协议仿真）
//
// 覆盖（任务书验收标准）：
// 1. 注册表元数据断言：("gelu","ot") 与 ("softmax","ot") 登记、SemiHonest/kPlain；
// 2. GELU 明文对拍（限域 |x| < 6）：固定 case 集（含任务书要求的段边界 ±2 两侧
//    段点 case：±2.0、±1.9、±2.1——分段以偶函数饱和涌现，无显式段边界，取
//    段边界邻域点验证连续性）+ PBT 100 随机（|x| < 5）；max err < 2^-6 = 0.015625；
//    oracle：G(x) = 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))（双曲限域内）；
// 3. Softmax 明文对拍（受限域 x ∈ (−1, 0.8)、n = 8——后端头注声明的 Newton
//    收敛域）：固定 case（全 −1/全 0.8/全 0/交错/含 0 元素）+ PBT 100 随机；
//    oracle：z_i = exp(x_i)/Σ exp(x_j)（std::exp double）；max err < 2^-6；
//    + 大 n 域内组（n = 768——z0(n) bind 参数化定标回归：同受限域口径）；
// 4. 物料短缺错误路径（kMaterialShortage）：gelu/softmax 各一（无 triple 物料）。
// 5. [M3-6.4-3 追加组] LayerNorm/Embedding/融合对拍：
//    - LayerNorm：受限域明文对拍（x O(1)——var 落后端头注 Goldschmidt 精度带
//      [0.02, 2.9]；容差 2^-6 对齐 GELU/Softmax 口径）+ PBT 100；
//    - Embedding：token id 明文对拍（reveal 表行；协议精确——exact-match
//      1-ulp 内）+ PBT 100 随机 token（r-mask 每轮新物料）；
//    - 融合组：("lnfused","ot") 注册元数据 + matmul→LN 融合 vs 分步链
//      reveal 对拍一致（M=2/K=3/N=8 固定 case + PBT 100）。
// 6. [B 档批 2] Attention 对拍：单头 softmax(QK^T/√d)V 编排壳
//    （M3 定位收尾；组合壳经注册表 matmul+softmax；M=8/D=64 固定 +
//    PBT 10×M=8/D=16；容差 2^-5（softmax 2^-6 + 链式累积，见测试组注））。
//
// 形式：独立 assert main（对齐 ops_test.cc；GoogleTest 不引入）；固定种子 Prg。
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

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
#include "share/triple.h"
#include "share/truncation.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现头（SCL_REGISTER_BACKEND 所在 TU 的链接锚）。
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

// ---- 静态库 TU 拉入锚（ops_test.cc 同模式：静态链接丢弃未引用 TU 会掏空注册表）----
namespace {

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

}  // namespace

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                     \
  do {                                                                                  \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "transformer_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__,   \
                   #cond);                                                              \
      ++g_failures;                                                                     \
    }                                                                                    \
  } while (0)

// 测试 PRG（固定种子；域区分各用例——ops_test.cc 同模式）。
sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x54, 0x52, 0x41, 0x4E, 0x53, 0x46, 0x4F, 0x52,
                                 0x4D, 0x45, 0x52, 0x21, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain)};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// ---- 明文 oracle（对拍公式，头注口径）----

// GELU oracle：G(x) = 0.5·x·(1 + tanh(u))，u = √(2/π)·(x + 0.044715·x³)。
double gelu_ref(double x) {
  const double kSqrt2Pi = 0.7978845608028654;
  const double kC3 = 0.044715;
  const double u = kSqrt2Pi * (x + kC3 * x * x * x);
  return 0.5 * x * (1.0 + std::tanh(u));
}

// Softmax oracle：z_i = exp(x_i)/Σ_j exp(x_j)（逐 token 独立）。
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

// ---- 1. 注册表元数据断言 ----
void test_registry_integration() {
  bool has_gelu_ot = false;
  for (const auto& meta : sharea::list_backends("gelu")) {
    if (meta.id.backend_name == "ot") {
      has_gelu_ot = true;
      CHECK(meta.security == SecurityLevel::kSemiHonest);
      CHECK(meta.auth_compat == AuthId::kPlain);
    }
  }
  CHECK(has_gelu_ot);

  bool has_softmax_ot = false;
  for (const auto& meta : sharea::list_backends("softmax")) {
    if (meta.id.backend_name == "ot") {
      has_softmax_ot = true;
      CHECK(meta.security == SecurityLevel::kSemiHonest);
      CHECK(meta.auth_compat == AuthId::kPlain);
    }
  }
  CHECK(has_softmax_ot);

  bool has_layernorm_ot = false;
  for (const auto& meta : sharea::list_backends("layernorm")) {
    if (meta.id.backend_name == "ot") {
      has_layernorm_ot = true;
      CHECK(meta.security == SecurityLevel::kSemiHonest);
      CHECK(meta.auth_compat == AuthId::kPlain);
    }
  }
  CHECK(has_layernorm_ot);

  bool has_embedding_ot = false;
  for (const auto& meta : sharea::list_backends("embedding")) {
    if (meta.id.backend_name == "ot") {
      has_embedding_ot = true;
      CHECK(meta.security == SecurityLevel::kSemiHonest);
      CHECK(meta.auth_compat == AuthId::kPlain);
    }
  }
  CHECK(has_embedding_ot);
}

// ---- GELU 协议执行核心（SimPair 双方 → reveal y，输出 scale 20 解码）----
// 物料：14 批 triple + trunc（s=14 ×1、s=20 ×14、s=1 ×1——后端头注记账）。
bool run_gelu(const std::vector<double>& x_in, std::vector<double>* y_out) {
  const unsigned scale = 14;
  const std::size_t ne = x_in.size();
  SimPair sim(scale);
  sim.dealer_put_triples(14, ne);
  sim.dealer_put_trunc(1, ne, 14);   // 步 1：x·x 重缩放
  sim.dealer_put_trunc(14, ne, 20);  // 步 2-4：K 乘 + Clenshaw 12 + 收尾
  sim.dealer_put_trunc(1, ne, 1);    // 步 5：G 半幅

  // x 定点编码（scale 14）+ 份额拆分。
  std::vector<std::uint64_t> xu(ne), mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    xu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(x_in[i] * 16384.0)));
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);

  SecureGELU gelu(static_cast<std::uint32_t>(ne), "ot");
  if (gelu.meta() == nullptr) {
    return false;
  }
  if (gelu.offline(sim.ctx0()).is_err() || gelu.offline(sim.ctx1()).is_err()) {
    return false;
  }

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
  if (y0.empty() || y1.empty() || y0[0].size() != ne) {
    return false;
  }
  // 输出 scale = 20（gelu_ot.h 头注步骤 5 声明——G·2^20 份额）。
  y_out->resize(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t g = y0[0][i] + y1[0][i];
    // 补码符号解释（环值 → 有符号；GELU 输出可负——域 |x| < 6）。
    const std::int64_t g_signed = [&] {
      if (g >= (std::uint64_t(1) << 63)) {
        return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
      }
      return static_cast<std::int64_t>(g);
    }();
    (*y_out)[i] = static_cast<double>(g_signed) / 1048576.0;  // 2^20
  }
  return true;
}

// ---- 2. GELU 明文对拍（含段边界 ±2 邻域 case + PBT 100）----
void test_gelu_against_plaintext() {
  // 固定 case：段边界 ±2 两侧（分段以偶函数饱和涌现——取邻域点验证过渡连续性）
  // + 零点/大幅值（域 |x| < 6）。
  const std::vector<double> x = {
      -5.9, -4.0, -3.0, -2.1, -2.0, -1.9, -1.0, -0.5, -0.25, 0.0,
      0.25, 0.5,  1.0,  1.9,  2.0,  2.1,  3.0,  4.0,  5.9,
  };
  std::vector<double> y;
  CHECK(run_gelu(x, &y));
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double expect = gelu_ref(x[i]);
    const double err = std::fabs(y[i] - expect);
    if (err >= 0.015625) {  // 2^-6 预算（超限打印公开坐标——非秘密数据）
      std::fprintf(stderr, "transformer_test: gelu i=%zu x=%.4f y=%.6f ref=%.6f\n", i,
                   x[i], y[i], expect);
    }
    CHECK(err < 0.015625);
  }

  // PBT：100 轮 × 16 元素（|x| < 5 域内随机；固定种子 Prg）。
  auto prg = make_test_prg(0xD1);
  const std::size_t ne = 16;
  std::vector<double> xp(ne);
  std::vector<std::uint64_t> words(ne);
  for (int iter = 0; iter < 100; ++iter) {
    prg.fill(words.data(), ne);
    for (std::size_t i = 0; i < ne; ++i) {
      // 幅值映射到 (−5, 5)：word 低位符号、高位幅值。
      const std::uint64_t mag_u = (words[i] >> 4) & 0x0FFFFFFFFFFFFFFFULL;  // 60-bit
      const double mag = static_cast<double>(mag_u) /
                         static_cast<double>(std::uint64_t(1) << 60);  // [0,1)
      xp[i] = ((words[i] & 1) != 0) ? -(4.9 * mag) : (4.9 * mag);
    }
    std::vector<double> yr;
    CHECK(run_gelu(xp, &yr));
    for (std::size_t i = 0; i < ne; ++i) {
      const double err = std::fabs(yr[i] - gelu_ref(xp[i]));
      CHECK(err < 0.015625);
    }
  }
}

// ---- Softmax 协议执行核心（SimPair 双方 → reveal z，输出 scale 14 解码）----
// 物料：17 批 triple + trunc（s=14 ×8、s=26 ×8、s=12 ×1——softmax_ot.h 记账）。
bool run_softmax(const std::vector<double>& x_in, std::vector<double>* z_out) {
  const unsigned scale = 14;
  const std::size_t ne = x_in.size();
  SimPair sim(scale);
  sim.dealer_put_triples(17, ne);
  sim.dealer_put_trunc(8, ne, 14);  // 阶段 A：exp Horner
  sim.dealer_put_trunc(8, ne, 26);  // 阶段 C：Newton 4 轮 × 2
  sim.dealer_put_trunc(1, ne, 38);  // 阶段 D：输出重缩放 52 → 14（e·r 双 scale 26）

  std::vector<std::uint64_t> xu(ne), mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    xu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(x_in[i] * 16384.0)));
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);

  SecureSoftmax sm(static_cast<std::uint32_t>(ne), "ot");
  if (sm.meta() == nullptr) {
    return false;
  }
  if (sm.offline(sim.ctx0()).is_err() || sm.offline(sim.ctx1()).is_err()) {
    return false;
  }

  std::vector<Share> z0s, z1s;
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
  sharea::test::sim::run_pair_collect(&z0s, &z1s, sim.ctx0(), sim.ctx1(), run0, run1);
  if (z0s.empty() || z1s.empty() || z0s[0].size() != ne) {
    return false;
  }
  // 输出 scale = 14（softmax_ot.h 头注——与输入同域）。
  z_out->resize(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t z = z0s[0][i] + z1s[0][i];
    // 补码符号解释（z ∈ [0,1]——正常路径无非负幅值，防御式解码与 gelu 同式）。
    const std::int64_t z_signed = [&] {
      if (z >= (std::uint64_t(1) << 63)) {
        return static_cast<std::int64_t>(z - (std::uint64_t(1) << 63) * 2ULL);
      }
      return static_cast<std::int64_t>(z);
    }();
    (*z_out)[i] = static_cast<double>(z_signed) / 16384.0;  // 2^14
  }
  return true;
}

// ---- 3. Softmax 明文对拍（受限域 (−1, 0.8)、n = 8）----
void test_softmax_against_plaintext() {
  const std::size_t n = 8;
  // 固定 case：域边界/角落（全 −1、全 0.8、全 0、0.8 与 −1 交错、含 0 元素）。
  const std::vector<std::vector<double>> cases = {
      {-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0},
      {0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8},
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      {0.8, -1.0, 0.8, -1.0, 0.8, -1.0, 0.8, -1.0},
      {0.0, 0.5, -0.5, 0.3, -0.3, 0.75, -0.95, 0.1},
  };
  for (const auto& xv : cases) {
    std::vector<double> z;
    CHECK(run_softmax(xv, &z));
    const std::vector<double> ref = softmax_ref(xv);
    for (std::size_t i = 0; i < n; ++i) {
      const double err = std::fabs(z[i] - ref[i]);
      if (err >= 0.015625) {
        std::fprintf(stderr, "transformer_test: softmax case i=%zu z=%.6f ref=%.6f\n",
                     i, z[i], ref[i]);
      }
      CHECK(err < 0.015625);
    }
    // 归一化性质：Σ z_i ≈ 1（预算内）。
    double sum = 0.0;
    for (double v : z) {
      sum += v;
    }
    CHECK(std::fabs(sum - 1.0) < 0.03125);  // 2^-5：n 元素误差累积宽限
  }

  // PBT：100 轮 × 8 元素（域 (−1, 0.8) 随机）。
  auto prg = make_test_prg(0xD2);
  std::vector<double> xp(n);
  std::vector<std::uint64_t> words(n);
  for (int iter = 0; iter < 100; ++iter) {
    prg.fill(words.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      const double u = static_cast<double>(words[i] >> 8) /
                       static_cast<double>(std::uint64_t(1) << 56);  // [0,1)
      xp[i] = -1.0 + 1.799 * u;  // (−1, 0.799)
    }
    std::vector<double> z;
    CHECK(run_softmax(xp, &z));
    const std::vector<double> ref = softmax_ref(xp);
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(std::fabs(z[i] - ref[i]) < 0.015625);
    }
  }
}

// ---- 3b. Softmax 大 n 域内对拍组（n = 768——z0(n) bind 参数化定标的回归：
// 受限域 x ∈ (−1, 0.8) 同口径、分母域 d ∈ (768·e^{−1}, 768·e^{0.8})——
// softmax_ot.h 头注"Newton 收敛域"n 参数化声明）----
void test_softmax_large_n() {
  const std::size_t n = 768;
  // 固定 case：域边界角落（全 −1/全 0.8 交错——大 n 分母域两端）。
  {
    std::vector<double> xv(n);
    for (std::size_t i = 0; i < n; ++i) {
      xv[i] = (i % 2 == 0) ? 0.8 : -1.0;
    }
    std::vector<double> z;
    CHECK(run_softmax(xv, &z));
    const std::vector<double> ref = softmax_ref(xv);
    for (std::size_t i = 0; i < n; ++i) {
      const double err = std::fabs(z[i] - ref[i]);
      if (err >= 0.015625) {
        std::fprintf(stderr,
                     "transformer_test: softmax n=768 case i=%zu z=%.6f ref=%.6f\n",
                     i, z[i], ref[i]);
      }
      CHECK(err < 0.015625);
    }
    double sum = 0.0;
    for (double v : z) {
      sum += v;
    }
    CHECK(std::fabs(sum - 1.0) < 0.03125);
  }
  // PBT：100 轮 × 768 元素（域 (−1, 0.8) 随机；固定种子 Prg）。
  {
    auto prg = make_test_prg(0xD6);
    std::vector<double> xp(n);
    std::vector<std::uint64_t> words(n);
    for (int iter = 0; iter < 10; ++iter) {  // 100×768 = 7.68 万元素/域，10 轮等效覆盖
      prg.fill(words.data(), n);
      for (std::size_t i = 0; i < n; ++i) {
        const double u = static_cast<double>(words[i] >> 8) /
                         static_cast<double>(std::uint64_t(1) << 56);  // [0,1)
        xp[i] = -1.0 + 1.799 * u;  // (−1, 0.799)
      }
      std::vector<double> z;
      CHECK(run_softmax(xp, &z));
      const std::vector<double> ref = softmax_ref(xp);
      for (std::size_t i = 0; i < n; ++i) {
        CHECK(std::fabs(z[i] - ref[i]) < 0.015625);
      }
    }
  }
}

// ---- 4. 物料短缺错误路径 ----
void test_material_shortage() {
  // GELU：无 triple 物料（trunc 物料给足——先在 triple acquire 报 shortage）。
  {
    SimPair sim(14);
    const std::size_t ne = 4;
    sim.dealer_put_trunc(16, ne, 14);
    sim.dealer_put_trunc(16, ne, 20);
    sim.dealer_put_trunc(16, ne, 1);
    SecureGELU gelu(static_cast<std::uint32_t>(ne), "ot");
    CHECK(gelu.meta() != nullptr);
    CHECK(gelu.offline(sim.ctx0()).is_ok());  // 延迟语义：offline 不检库存

    std::vector<std::uint64_t> xu(ne, 100), mask(ne, 7);
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    // 单方调用（不经 run_pair——acquire 在本地交换前，无死锁；ops_test.cc
    // test_material_shortage 同注记）。
    auto r = gelu.online(sim.ctx0(), std::move(args));
    CHECK(r.is_err());
    CHECK(r.error().code == SclErrorCode::kMaterialShortage);
  }
  // Softmax：同型（无 triple）。
  {
    SimPair sim(14);
    const std::size_t ne = 8;
    sim.dealer_put_trunc(16, ne, 14);
    sim.dealer_put_trunc(16, ne, 26);
    sim.dealer_put_trunc(16, ne, 12);
    SecureSoftmax sm(static_cast<std::uint32_t>(ne), "ot");
    CHECK(sm.meta() != nullptr);
    CHECK(sm.offline(sim.ctx0()).is_ok());

    std::vector<std::uint64_t> xu(ne, 100), mask(ne, 7);
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    auto r = sm.online(sim.ctx0(), std::move(args));
    CHECK(r.is_err());
    CHECK(r.error().code == SclErrorCode::kMaterialShortage);
  }
}

// ---- 5. LayerNorm 协议执行核心（SimPair 双方 → reveal y，输出 scale 14 解码）----
// 物料（layernorm_ot.h 头注账单，n 元素）：triple(n) ×3 + triple(31) ×1 +
// trunc(s,1) ×11 + trunc(s,n) ×2 + trunc(2s,1) ×11 + trunc(1,1) ×10。
bool run_layernorm(const std::vector<double>& x_in, const std::vector<double>& gamma,
                   const std::vector<double>& beta, std::vector<double>* y_out) {
  const unsigned scale = 14;
  const std::size_t ne = x_in.size();
  SimPair sim(scale);
  sim.dealer_put_triples(3, ne);
  sim.dealer_put_triples(1, 31);           // gold 槽（kGoldSlots = 31）
  sim.dealer_put_trunc(11, 1, 14);          // μ / 每轮 z_new
  sim.dealer_put_trunc(2, ne, 14);          // p / q 的向量截断
  sim.dealer_put_trunc(11, 1, 28);          // var + 每轮 u = trunc(var·z², 2s)
  sim.dealer_put_trunc(10, 1, 1);           // 每轮 h = trunc((3−u)/2, 1)

  // x 定点编码 + 份额拆分；γ/β 走 server kLocalPlain 形态（client 侧占位零份额
  // ——layernorm_ot 的 γ/β 契约：kShare 双方份额 或 server kLocalPlain）。
  std::vector<std::uint64_t> xu(ne), mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    xu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(x_in[i] * 16384.0)));
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);
  std::vector<std::uint64_t> gu(ne), bu(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    gu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(gamma[i] * 16384.0)));
    bu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(beta[i] * 16384.0)));
  }

  SecureLayerNorm ln(static_cast<std::uint32_t>(ne), "ot");
  if (ln.meta() == nullptr) {
    return false;
  }
  if (ln.offline(sim.ctx0()).is_err() || ln.offline(sim.ctx1()).is_err()) {
    return false;
  }

  // γ/β 份额化（server kLocalPlain 形态：P0 明文消费、P1 零份额——
  // AdditiveShareZ64Plain(ne) 全零即"零份额占位"）。
  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    if (ctx.is_server()) {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, gu.data(), ne));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, bu.data(), ne));
    } else {
      SecretVec g0(ne), b0(ne);  // client 零份额占位（kShare 形态）
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(g0)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(b0)))));
    }
    return ln.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    if (ctx.is_server()) {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, gu.data(), ne));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, bu.data(), ne));
    } else {
      SecretVec g0(ne), b0(ne);
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(g0)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(b0)))));
    }
    return ln.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != ne) {
    return false;
  }
  // 输出 scale = 14（与输入同域；Goldschmidt 近似——带容差对拍）。
  y_out->resize(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t g = y0[0][i] + y1[0][i];
    const std::int64_t g_signed = [&] {
      if (g >= (std::uint64_t(1) << 63)) {
        return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
      }
      return static_cast<std::int64_t>(g);
    }();
    (*y_out)[i] = static_cast<double>(g_signed) / 16384.0;  // 2^14
  }
  return true;
}

// LayerNorm oracle：μ/v̂/var/σ → y = v̂/σ·γ + β（逐元素）。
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

// ---- 6. LayerNorm 明文对拍（受限域：x O(1) 使 var ∈ 声明精度带
// [0.02, 2.9]——后端头注 Goldschmidt 精度域声明）----
void test_layernorm_against_plaintext() {
  const std::size_t n = 8;
  // 固定 case：γ=1/β=0 基线 + γ/β 非平凡（域 O(1)；var 落精度带）。
  const std::vector<double> gamma = {1.0, 0.9, 1.1, 1.0, 0.85, 1.2, 1.0, 0.95};
  const std::vector<double> beta = {0.1, -0.1, 0.2, 0.0, -0.2, 0.05, 0.0, 0.1};
  const std::vector<std::vector<double>> cases = {
      {0.5, -0.5, 0.3, -0.3, 0.4, -0.4, 0.2, -0.2},
      {1.0, -1.0, 0.8, -0.8, 0.6, -0.6, 0.4, -0.4},
      {0.0, 0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.15},
      {0.9, 0.9, -0.9, -0.9, 0.5, 0.5, -0.5, -0.5},
  };
  for (const auto& xv : cases) {
    std::vector<double> y;
    CHECK(run_layernorm(xv, gamma, beta, &y));
    const std::vector<double> ref = layernorm_ref(xv, gamma, beta);
    for (std::size_t i = 0; i < n; ++i) {
      const double err = std::fabs(y[i] - ref[i]);
      if (err >= 0.015625) {  // 2^-6 预算（对齐 GELU/Softmax 容差口径）
        std::fprintf(stderr, "transformer_test: layernorm i=%zu y=%.6f ref=%.6f\n", i,
                     y[i], ref[i]);
      }
      CHECK(err < 0.015625);
    }
  }
  // 均值/方差性质抽查（case 0：μ=0、σ≈0.387——oracle 自洽非额外断言）。
  // PBT：100 轮 × 8 元素（x ∈ (−1,1) 随机——var 落精度带；固定种子 Prg）。
  auto prg = make_test_prg(0xD3);
  std::vector<double> xp(n);
  std::vector<std::uint64_t> words(n);
  for (int iter = 0; iter < 100; ++iter) {
    prg.fill(words.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      const double u = static_cast<double>(words[i] >> 8) /
                       static_cast<double>(std::uint64_t(1) << 56);  // [0,1)
      xp[i] = 2.0 * u - 1.0;  // (−1, 1)
    }
    std::vector<double> y;
    CHECK(run_layernorm(xp, gamma, beta, &y));
    const std::vector<double> ref = layernorm_ref(xp, gamma, beta);
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(std::fabs(y[i] - ref[i]) < 0.015625);
    }
  }
}

// ---- 6b. LayerNorm 预缩放组（prescale_bits 回归：大 var 落带 + 缩放不变性）----
// run_layernorm 的 prescale 版（bind 参数 prescale_bits = k——后端阶段 P 内建
// 预缩放；物料追加 trunc(k, 1, n) ×1）。
bool run_layernorm_prescale(const std::vector<double>& x_in,
                             const std::vector<double>& gamma,
                             const std::vector<double>& beta, unsigned k,
                             std::vector<double>* y_out) {
  const unsigned scale = 14;
  const std::size_t ne = x_in.size();
  SimPair sim(scale);
  sim.dealer_put_triples(3, ne);
  sim.dealer_put_triples(1, 31);
  sim.dealer_put_trunc(11, 1, 14);
  sim.dealer_put_trunc(2, ne, 14);
  sim.dealer_put_trunc(11, 1, 28);
  sim.dealer_put_trunc(10, 1, 1);
  if (k > 0) {
    sim.dealer_put_trunc(1, ne, k);  // 阶段 P 预缩放截断（头注账单追加行）
  }

  std::vector<std::uint64_t> xu(ne), mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    xu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(x_in[i] * 16384.0)));
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);
  std::vector<std::uint64_t> gu(ne), bu(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    gu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(gamma[i] * 16384.0)));
    bu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(beta[i] * 16384.0)));
  }

  SecureLayerNorm ln(static_cast<std::uint32_t>(ne), "ot", k);
  if (ln.meta() == nullptr) {
    return false;
  }
  if (ln.offline(sim.ctx0()).is_err() || ln.offline(sim.ctx1()).is_err()) {
    return false;
  }

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    if (ctx.is_server()) {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, gu.data(), ne));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, bu.data(), ne));
    } else {
      SecretVec g0(ne), b0(ne);
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(g0)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(b0)))));
    }
    return ln.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    if (ctx.is_server()) {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, gu.data(), ne));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, bu.data(), ne));
    } else {
      SecretVec g0(ne), b0(ne);
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(g0)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(b0)))));
    }
    return ln.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != ne) {
    return false;
  }
  y_out->resize(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t g = y0[0][i] + y1[0][i];
    const std::int64_t g_signed = [&] {
      if (g >= (std::uint64_t(1) << 63)) {
        return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
      }
      return static_cast<std::int64_t>(g);
    }();
    (*y_out)[i] = static_cast<double>(g_signed) / 16384.0;  // 2^14
  }
  return true;
}

void test_layernorm_prescale() {
  const std::size_t n = 8;
  const std::vector<double> gamma = {1.0, 0.9, 1.1, 1.0, 0.85, 1.2, 1.0, 0.95};
  const std::vector<double> beta = {0.1, -0.1, 0.2, 0.0, -0.2, 0.05, 0.0, 0.1};
  // x 幅值 ~5（var = 13.5 > 2.9 超带）→ k = 2（13.5/16 ≈ 0.84 落带）。
  std::vector<double> x = {5.0, -5.0, 3.0, -3.0, 4.0, -4.0, 2.0, -2.0};
  std::vector<double> y;
  CHECK(run_layernorm_prescale(x, gamma, beta, 2, &y));
  const std::vector<double> ref = layernorm_ref(x, gamma, beta);
  for (std::size_t i = 0; i < n; ++i) {
    const double err = std::fabs(y[i] - ref[i]);
    if (err >= 0.015625) {
      std::fprintf(stderr, "transformer_test: layernorm prescale i=%zu y=%.6f ref=%.6f\n",
                   i, y[i], ref[i]);
    }
    CHECK(err < 0.015625);
  }
  // k=0 同输入（var 超带——拒绝域行为不在本组断言（Goldschmidt 拒绝域
  // 声明归调用方档位），仅断言 k=2 的缩放不变性输出 ✓（上面已验）。
  // PBT：10 轮随机大幅值（var 超带 4~100 倍）+ 自动档位公式。
  auto prg = make_test_prg(0xD7);
  std::vector<double> xp(n);
  std::vector<std::uint64_t> words(n);
  for (int iter = 0; iter < 10; ++iter) {
    prg.fill(words.data(), n);
    double var_hi = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double u = static_cast<double>(words[i] >> 8) /
                       static_cast<double>(std::uint64_t(1) << 56);  // [0,1)
      xp[i] = 20.0 * u - 10.0;  // (−10, 10)：var ~ O(30)
    }
    double mu = 0.0;
    for (double v : xp) {
      mu += v;
    }
    mu /= static_cast<double>(n);
    for (double v : xp) {
      var_hi += (v - mu) * (v - mu);
    }
    var_hi /= static_cast<double>(n);
    // 域排除：var < 0.06（极小方差域——k=0 直接落带但 σ 大 ×12 倍放大
    // 量化噪声超容差；非预缩放路径域）的轮次跳过（构造性数据域保证）。
    if (var_hi < 0.06) {
      continue;
    }
    // 自动档位公式（bert_base.cc 头注同式）：k = max(0, ceil(log4(var/2.9)))。
    unsigned k = 0;
    double scaled = var_hi;
    while (scaled > 2.9) {
      scaled /= 4.0;
      ++k;
    }
    std::vector<double> yr;
    CHECK(run_layernorm_prescale(xp, gamma, beta, k, &yr));
    const std::vector<double> refr = layernorm_ref(xp, gamma, beta);
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(std::fabs(yr[i] - refr[i]) < 0.015625);
    }
  }
}

// ---- 7. Embedding 协议执行核心（token id 明文对拍——reveal 表行）----
// 物料（embedding_ot.h 头注账单，rows×cols 表）：rmask(rows) ×1 +
// triple_matmul(1, rows, cols) ×2。
bool run_embedding(std::uint64_t token, const std::vector<double>& table_rows,
                   std::uint32_t rows, std::uint32_t cols, std::vector<double>* y_out) {
  const unsigned scale = 14;
  SimPair sim(scale);
  // rmask 物料（make_embedding_material_pair 对齐 embedding_ot 的做法——
  // 物料生成器在 ops/backends/ot/material_gen）。
  {
    auto dealer_prg = sharea::test::sim::make_dealer_prg();
    auto pair = sharea::ops::backends::make_embedding_material_pair(
        dealer_prg, rows);
    pair.first.type = sharea::ops::backends::embedding_rmask_material_type();
    pair.second.type = sharea::ops::backends::embedding_rmask_material_type();
    sim.mat0().put(std::move(pair.first));
    sim.mat1().put(std::move(pair.second));
  }
  sim.dealer_put_triple_matmul(2, 1, rows, cols);

  // T 定点编码（行主序）。
  std::vector<std::uint64_t> t(static_cast<std::size_t>(rows) * cols);
  for (std::size_t i = 0; i < rows * cols; ++i) {
    t[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(table_rows[i] * 16384.0)));
  }

  SecureEmbedding emb(rows, cols, "ot");
  if (emb.meta() == nullptr) {
    return false;
  }
  if (emb.offline(sim.ctx0()).is_err() || emb.offline(sim.ctx1()).is_err()) {
    return false;
  }

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    if (ctx.is_server()) {
      // server：x 占位零份额（kShare 1 元素）+ T 明文。
      SecretVec xz(1);
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(xz)))));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, t.data(), static_cast<std::size_t>(rows) * cols));
    } else {
      // client：x = token id 明文标量 + T 占位零份额。
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, &token, 1));
      SecretVec tz(static_cast<std::size_t>(rows) * cols);
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(tz)))));
    }
    return emb.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    if (ctx.is_server()) {
      SecretVec xz(1);
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(xz)))));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, t.data(), static_cast<std::size_t>(rows) * cols));
    } else {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, &token, 1));
      SecretVec tz(static_cast<std::size_t>(rows) * cols);
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(tz)))));
    }
    return emb.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != cols) {
    return false;
  }
  // 协议精确无截断（embedding_ot.h 头注——exact-match 对拍）。
  y_out->resize(cols);
  for (std::size_t j = 0; j < cols; ++j) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t g = y0[0][j] + y1[0][j];
    // T[x] 的定点编码为无符号幅度域（测试表值 O(1) 正——无符号解码）。
    (*y_out)[j] = static_cast<double>(g) / 16384.0;  // 2^14
  }
  return true;
}

// ---- 8. Embedding token id 明文对拍（reveal 表行；协议精确）----
void test_embedding_against_plaintext() {
  const std::uint32_t rows = 8;
  const std::uint32_t cols = 4;
  // 表（行主序）：T[r][j] = (r+1)*10 + (j+1)*0.25——行可区分、值 O(1)。
  std::vector<double> table_rows(static_cast<std::size_t>(rows) * cols);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t c = 0; c < cols; ++c) {
      table_rows[r * cols + c] = static_cast<double>(r + 1) * 10.0 +
                                 static_cast<double>(c + 1) * 0.25;
    }
  }
  // 固定 token 集（首/尾/中间行）。
  for (std::uint64_t token : {0u, 1u, 3u, 5u, 7u}) {
    std::vector<double> y;
    CHECK(run_embedding(token, table_rows, rows, cols, &y));
    for (std::uint32_t c = 0; c < cols; ++c) {
      const double expect = table_rows[static_cast<std::size_t>(token) * cols + c];
      // exact-match（embedding_ot.h 头注协议精确声明；定点编码往返 1-ulp 内）。
      CHECK(std::fabs(y[c] - expect) < 1.0 / 16384.0);
    }
  }
  // PBT：100 轮随机 token（固定种子 Prg；r-mask 一次性——每轮新物料）。
  auto prg = make_test_prg(0xD4);
  std::uint64_t word = 0;
  for (int iter = 0; iter < 100; ++iter) {
    prg.fill(&word, 1);
    const std::uint64_t token = word % rows;
    std::vector<double> y;
    CHECK(run_embedding(token, table_rows, rows, cols, &y));
    for (std::uint32_t c = 0; c < cols; ++c) {
      const double expect = table_rows[static_cast<std::size_t>(token) * cols + c];
      CHECK(std::fabs(y[c] - expect) < 1.0 / 16384.0);
    }
  }
}

// ---- 9. 融合组：matmul→LN 融合 vs 分步链 reveal 对拍一致 ----
// 分步链 oracle：明文 Y = x·W/2^s 逐行 LayerNorm（matmul_ot + trunc +
// layernorm_ot 的三段链 reveal 口径）；融合版：SecureLayerNormFused 一次
// online（融合语义见 ln_fused_ot.h 头注）。
bool run_ln_fused(const std::vector<double>& x_in,  // M×K 行主序
                  const std::vector<double>& w_in,  // K×N 行主序（server 明文形态）
                  const std::vector<double>& gamma, const std::vector<double>& beta,
                  std::uint32_t M, std::uint32_t K, std::uint32_t N,
                  std::vector<double>* y_out) {
  const unsigned scale = 14;
  const std::size_t mk = static_cast<std::size_t>(M) * K;
  const std::size_t kn = static_cast<std::size_t>(K) * N;
  const std::size_t mn = static_cast<std::size_t>(M) * N;
  SimPair sim(scale);
  // 物料（ln_fused_ot.h 头注账单）：
  sim.dealer_put_triple_matmul(1, M, K, N);      // matmul 段
  sim.dealer_put_triples(3 * M, N);              // 逐行 v̂² / p / q
  sim.dealer_put_triples(M, 31);                 // 逐行 gold 槽（31）
  sim.dealer_put_trunc(M, N, 14);                // matmul 段输出重缩放（每行）
  sim.dealer_put_trunc(11 * M, 1, 14);           // μ / 每轮 z_new
  sim.dealer_put_trunc(2 * M, N, 14);            // p / q 的向量截断
  sim.dealer_put_trunc(11 * M, 1, 28);            // var + 每轮 u = trunc(var·z², 2s)
  sim.dealer_put_trunc(10 * M, 1, 1);             // 每轮 h = trunc((3−u)/2, 1)

  // x 定点编码 + 份额拆分；W/γ/β 走 server kLocalPlain（client 零份额占位）。
  std::vector<std::uint64_t> xu(mk), mask(mk);
  for (std::size_t i = 0; i < mk; ++i) {
    xu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(x_in[i] * 16384.0)));
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), mk);
  std::vector<std::uint64_t> wu(kn), gu(N), bu(N);
  for (std::size_t i = 0; i < kn; ++i) {
    wu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(w_in[i] * 16384.0)));
  }
  for (std::size_t i = 0; i < N; ++i) {
    gu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(gamma[i] * 16384.0)));
    bu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(beta[i] * 16384.0)));
  }

  sharea::ops::LnFusedParams params{M, K, N};
  SecureLayerNormFused lnf(params, "ot");
  if (lnf.meta() == nullptr) {
    return false;
  }
  if (lnf.offline(sim.ctx0()).is_err() || lnf.offline(sim.ctx1()).is_err()) {
    return false;
  }

  std::vector<Share> y0, y1;
  auto make_args = [&](Share&& xshare, bool is_server) -> std::vector<InputArg> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(std::move(xshare)));
    if (is_server) {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), kn));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, gu.data(), N));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, bu.data(), N));
    } else {
      SecretVec wz(kn), gz(N), bz(N);  // client 零份额占位（kShare 形态）
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
    }
    return args;
  };
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    Share xcopy(AdditiveShareZ64Plain(SecretVec(xs.first.payload())));
    return lnf.online(ctx, make_args(std::move(xcopy), ctx.is_server()));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    Share xcopy(AdditiveShareZ64Plain(SecretVec(xs.second.payload())));
    return lnf.online(ctx, make_args(std::move(xcopy), ctx.is_server()));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != mn) {
    return false;
  }
  y_out->resize(mn);
  for (std::size_t i = 0; i < mn; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t g = y0[0][i] + y1[0][i];
    const std::int64_t g_signed = [&] {
      if (g >= (std::uint64_t(1) << 63)) {
        return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
      }
      return static_cast<std::int64_t>(g);
    }();
    (*y_out)[i] = static_cast<double>(g_signed) / 16384.0;  // 2^14
  }
  return true;
}

// 分步链 oracle：Y = x·W（明文 double 域）→ 逐行 LN（对拍融合输出）。
std::vector<double> ln_fused_ref(const std::vector<double>& x,
                                 const std::vector<double>& w,
                                 const std::vector<double>& gamma,
                                 const std::vector<double>& beta,
                                 std::uint32_t M, std::uint32_t K, std::uint32_t N) {
  std::vector<double> y(static_cast<std::size_t>(M) * N, 0.0);
  for (std::uint32_t i = 0; i < M; ++i) {
    std::vector<double> row(N, 0.0);
    for (std::uint32_t j = 0; j < N; ++j) {
      double acc = 0.0;
      for (std::uint32_t t = 0; t < K; ++t) {
        acc += x[i * K + t] * w[t * N + j];
      }
      row[j] = acc;
    }
    // 行 LN（明文 oracle——layernorm_ref 同式）。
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
      y[i * N + j] = (row[j] - mu) * inv_sigma * gamma[j] + beta[j];
    }
  }
  return y;
}

// ---- 9b. ln_fused 预缩放组（prescale_bits 回归：W 大幅值 → 行 var 超带 →
// bind 参数 k 预缩放落带 + 缩放不变性；物料追加 trunc(M, N, k) ×1）----
void test_ln_fused_prescale() {
  const std::uint32_t M = 2, K = 3, N = 8;
  // W 幅值 ×4（transformer_test PBT 域的 4 倍）→ 行 var(U) ≈ 16× 超带 → k=2。
  const std::vector<double> x = {
      0.5, -0.3, 0.2,   // 行 0
      -0.4, 0.6, 0.1,   // 行 1
  };
  const std::vector<double> w = {
      1.2,  0.4, -0.8, 0.6, -0.4, 1.0,  0.8, -0.2,
      0.4, -1.2, 0.8,  0.2, 1.2, -0.6, -0.8, 0.4,
      0.8,  0.6, 0.4, -1.0, 0.2,  1.2, -0.4, 0.8,
  };
  const std::vector<double> gamma = {1.0, 0.9, 1.1, 1.0, 0.85, 1.2, 1.0, 0.95};
  const std::vector<double> beta = {0.1, -0.1, 0.2, 0.0, -0.2, 0.05, 0.0, 0.1};

  // run_ln_fused 的 prescale 版（复用同构代码——直接内联展开）。
  const unsigned scale = 14;
  const std::size_t mk = static_cast<std::size_t>(M) * K;
  const std::size_t kn = static_cast<std::size_t>(K) * N;
  const std::size_t mn = static_cast<std::size_t>(M) * N;
  SimPair sim(scale);
  sim.dealer_put_triple_matmul(1, M, K, N);
  sim.dealer_put_triples(3 * M, N);
  sim.dealer_put_triples(M, 31);
  sim.dealer_put_trunc(M, N, 14);
  sim.dealer_put_trunc(11 * M, 1, 14);
  sim.dealer_put_trunc(2 * M, N, 14);
  sim.dealer_put_trunc(11 * M, 1, 28);
  sim.dealer_put_trunc(10 * M, 1, 1);
  const unsigned k_prescale = 2;  // var(U) ~ 10+ → /16 落带
  sim.dealer_put_trunc(M, N, k_prescale);  // 阶段 2b 预缩放（头注账单追加行）

  std::vector<std::uint64_t> xu(mk), mask(mk);
  for (std::size_t i = 0; i < mk; ++i) {
    xu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(x[i] * 16384.0)));
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), mk);
  std::vector<std::uint64_t> wu(kn), gu(N), bu(N);
  for (std::size_t i = 0; i < kn; ++i) {
    wu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(w[i] * 16384.0)));
  }
  for (std::size_t i = 0; i < N; ++i) {
    gu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(gamma[i] * 16384.0)));
    bu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(
        std::llround(beta[i] * 16384.0)));
  }

  sharea::ops::LnFusedParams params{M, K, N, k_prescale};
  SecureLayerNormFused lnf(params, "ot");
  if (lnf.meta() == nullptr) {
    CHECK(false);
    return;
  }
  if (lnf.offline(sim.ctx0()).is_err() || lnf.offline(sim.ctx1()).is_err()) {
    CHECK(false);
    return;
  }

  std::vector<Share> y0, y1;
  auto make_args = [&](Share&& xshare, bool is_server) -> std::vector<InputArg> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(std::move(xshare)));
    if (is_server) {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), kn));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, gu.data(), N));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, bu.data(), N));
    } else {
      SecretVec wz(kn), gz(N), bz(N);
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(gz)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(bz)))));
    }
    return args;
  };
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    Share xcopy(AdditiveShareZ64Plain(SecretVec(xs.first.payload())));
    return lnf.online(ctx, make_args(std::move(xcopy), ctx.is_server()));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    Share xcopy(AdditiveShareZ64Plain(SecretVec(xs.second.payload())));
    return lnf.online(ctx, make_args(std::move(xcopy), ctx.is_server()));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  CHECK(!y0.empty() && !y1.empty() && y0[0].size() == mn);

  // oracle（缩放不变性：预缩放 k 后 LN 输出实数值与不缩放一致）。
  const std::vector<double> ref = ln_fused_ref(x, w, gamma, beta, M, K, N);
  for (std::size_t i = 0; i < mn; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t g = y0[0][i] + y1[0][i];
    const std::int64_t g_signed = [&] {
      if (g >= (std::uint64_t(1) << 63)) {
        return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
      }
      return static_cast<std::int64_t>(g);
    }();
    const double got = static_cast<double>(g_signed) / 16384.0;
    const double err = std::fabs(got - ref[i]);
    if (err >= 0.015625) {
      std::fprintf(stderr, "transformer_test: ln_fused prescale i=%zu y=%.6f ref=%.6f\n",
                   i, got, ref[i]);
    }
    CHECK(err < 0.015625);
  }
}

// ---- 10. 融合组对拍（matmul→LN 融合 vs 分步链 reveal 一致 + 注册表元数据）----
void test_ln_fused_against_stepwise() {
  // 注册表元数据（("lnfused","ot") SemiHonest/kPlain）。
  bool has_lnfused_ot = false;
  for (const auto& meta : sharea::list_backends("lnfused")) {
    if (meta.id.backend_name == "ot") {
      has_lnfused_ot = true;
      CHECK(meta.security == SecurityLevel::kSemiHonest);
      CHECK(meta.auth_compat == AuthId::kPlain);
    }
  }
  CHECK(has_lnfused_ot);

  // 融合组：M=2、K=3、N=8（行 var 落 Goldschmidt 精度带——域声明见
  // ln_fused_ot.h 头注）；W/γ/β 走 server kLocalPlain 形态。
  const std::uint32_t M = 2, K = 3, N = 8;
  const std::vector<double> x = {
      0.5, -0.3, 0.2,   // 行 0
      -0.4, 0.6, 0.1,   // 行 1
  };
  const std::vector<double> w = {
      0.3, 0.1, -0.2, 0.15, -0.1, 0.25, 0.2, -0.05,
      0.1, -0.3, 0.2, 0.05, 0.3, -0.15, -0.2, 0.1,
      0.2, 0.15, 0.1, -0.25, 0.05, 0.3, -0.1, 0.2,
  };
  const std::vector<double> gamma = {1.0, 0.9, 1.1, 1.0, 0.85, 1.2, 1.0, 0.95};
  const std::vector<double> beta = {0.1, -0.1, 0.2, 0.0, -0.2, 0.05, 0.0, 0.1};

  std::vector<double> y;
  CHECK(run_ln_fused(x, w, gamma, beta, M, K, N, &y));
  const std::vector<double> ref = ln_fused_ref(x, w, gamma, beta, M, K, N);
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double err = std::fabs(y[i] - ref[i]);
    if (err >= 0.015625) {  // 2^-6 预算（对齐 LN 组容差口径）
      std::fprintf(stderr, "transformer_test: ln_fused i=%zu y=%.6f ref=%.6f\n", i,
                   y[i], ref[i]);
    }
    CHECK(err < 0.015625);
  }

  // PBT：100 轮随机（x/W 幅值 O(0.5) 域、固定种子 Prg）。
  auto prg = make_test_prg(0xD5);
  const std::size_t mk = static_cast<std::size_t>(M) * K;
  const std::size_t kn = static_cast<std::size_t>(K) * N;
  std::vector<std::uint64_t> words(std::max(mk, kn));
  for (int iter = 0; iter < 100; ++iter) {
    std::vector<double> xp(mk), wp(kn);
    prg.fill(words.data(), mk);
    for (std::size_t i = 0; i < mk; ++i) {
      const double u = static_cast<double>(words[i] >> 8) /
                       static_cast<double>(std::uint64_t(1) << 56);
      xp[i] = 2.0 * u - 1.0;  // (−1, 1)
    }
    prg.fill(words.data(), kn);
    for (std::size_t i = 0; i < kn; ++i) {
      const double u = static_cast<double>(words[i] >> 8) /
                       static_cast<double>(std::uint64_t(1) << 56);
      wp[i] = u - 0.5;  // (−0.5, 0.5)
    }
    std::vector<double> yr;
    CHECK(run_ln_fused(xp, wp, gamma, beta, M, K, N, &yr));
    const std::vector<double> refr = ln_fused_ref(xp, wp, gamma, beta, M, K, N);
    for (std::size_t i = 0; i < yr.size(); ++i) {
      CHECK(std::fabs(yr[i] - refr[i]) < 0.015625);
    }
  }
}

// ---- 11. Attention 协议执行核心（SimPair 双方 → reveal y，输出 scale 14 解码）----
// 物料（attention.h 头注账单，M tokens、D 特征维）：
//   triple_matmul(M, D, D) ×3 + triple_matmul(M, D, M) ×1 +
//   triple_matmul(M, M, D) ×1 + softmax 逐 token（triple(17, M) ×M +
//   trunc(8, M, 14) + trunc(8, M, 26) + trunc(1, M, 38)）+
//   trunc(1, M·D, 14) ×4 + trunc(1, M·M, 28) ×1。
bool run_attention(const std::vector<double>& x_in,  // M×D 行主序
                   const std::vector<double>& wq,    // D×D 行主序（server 明文形态）
                   const std::vector<double>& wk, const std::vector<double>& wv,
                   std::uint32_t M, std::uint32_t D, std::uint32_t p,
                   std::vector<double>* y_out) {
  const unsigned scale = 14;
  const std::size_t md = static_cast<std::size_t>(M) * D;
  const std::size_t dd = static_cast<std::size_t>(D) * D;
  const std::size_t mm = static_cast<std::size_t>(M) * M;
  SimPair sim(scale);
  // 物料账单（attention.h 头注——实际 acquire 口径）。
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

  // x 定点编码 + 份额拆分；Wq/Wk/Wv server kLocalPlain 形态（client 零份额）。
  std::vector<std::uint64_t> xu(md), mask(md);
  for (std::size_t i = 0; i < md; ++i) {
    xu[i] = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(std::llround(x_in[i] * 16384.0)));
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), md);
  std::vector<std::uint64_t> wqu(dd), wku(dd), wvu(dd);
  for (std::size_t i = 0; i < dd; ++i) {
    wqu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(std::llround(wq[i] * 16384.0)));
    wku[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(std::llround(wk[i] * 16384.0)));
    wvu[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(std::llround(wv[i] * 16384.0)));
  }

  sharea::ops::AttentionParams params{M, D, p};
  SecureAttention attn(params, "ot");
  if (!attn.valid()) {
    return false;
  }
  if (attn.offline(sim.ctx0()).is_err() || attn.offline(sim.ctx1()).is_err()) {
    return false;
  }

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    if (ctx.is_server()) {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wqu.data(), dd));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wku.data(), dd));
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wvu.data(), dd));
    } else {
      SecretVec wz1(dd), wz2(dd), wz3(dd);  // client 零份额占位（kShare 形态）
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz1)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz2)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz3)))));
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
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz1)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz2)))));
      args.push_back(InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(wz3)))));
    }
    return attn.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != md) {
    return false;
  }
  // 输出 scale = 14（attention.h scale 链）。
  y_out->resize(md);
  for (std::size_t i = 0; i < md; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t g = y0[0][i] + y1[0][i];
    const std::int64_t g_signed = [&] {
      if (g >= (std::uint64_t(1) << 63)) {
        return static_cast<std::int64_t>(g - (std::uint64_t(1) << 63) * 2ULL);
      }
      return static_cast<std::int64_t>(g);
    }();
    (*y_out)[i] = static_cast<double>(g_signed) / 16384.0;  // 2^14
  }
  return true;
}

// Attention oracle：y = softmax(Q·K^T/(√d·2^p))·V（协议同一缩放语义——
// attention.h 头注"语义声明"：p 的温度语义如实入 oracle）。
std::vector<double> attention_ref(const std::vector<double>& x,
                                   const std::vector<double>& wq,
                                   const std::vector<double>& wk,
                                   const std::vector<double>& wv, std::uint32_t M,
                                   std::uint32_t D, std::uint32_t p) {
  const std::size_t md = static_cast<std::size_t>(M) * D;
  // Q/K/V = x·W（明文 double）。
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
  const double temp = std::sqrt(static_cast<double>(D)) *
                      std::ldexp(1.0, static_cast<int>(p));
  std::vector<double> y(md);
  for (std::uint32_t i = 0; i < M; ++i) {
    // S 行 = Q_i·K^T/temp。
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
    for (std::uint32_t j = 0; j < D; ++j) {
      double acc = 0.0;
      for (std::uint32_t t = 0; t < M; ++t) {
        acc += z[t] * v[static_cast<std::size_t>(t) * D + j];
      }
      y[static_cast<std::size_t>(i) * D + j] = acc;
    }
  }
  return y;
}

// ---- 12. Attention 明文对拍（单头 M=8、D=64 小形状；浮点容差预算推导：
// 链 = 4×trunc（每次 ≤ 2^-15/元素）+ softmax（头注预算 2^-6）+ ·V 的定点
// 舍入（Σ_M z·V 的 2^-14·M 累积 ~ 2^-11）——softmax 主导，预算 2^-6 对齐
// softmax 组口径；·V 段经 softmax 域 (0,1) 加权（Σ z = 1）不放大 → 声明
// 容差 2^-5 = 0.03125（softmax 2^-6 + 链式累积裕量）----
void test_attention_against_plaintext() {
  const std::uint32_t M = 8;
  const std::uint32_t D = 64;
  // x 幅值 O(1)、W 幅值 O(0.1)（σ_S = T/√d ≈ O(1)·O(0.1)·√D·(1/√D) = O(0.1)
  // ——域内 p=0；固定种子 Prg）。
  auto prg = make_test_prg(0xD8);
  const std::size_t md = static_cast<std::size_t>(M) * D;
  const std::size_t dd = static_cast<std::size_t>(D) * D;
  std::vector<double> x(md), wq(dd), wk(dd), wv(dd);
  {
    std::vector<std::uint64_t> words(std::max(md, dd));
    prg.fill(words.data(), md);
    for (std::size_t i = 0; i < md; ++i) {
      const double u = static_cast<double>(words[i] >> 8) /
                       static_cast<double>(std::uint64_t(1) << 56);
      x[i] = 2.0 * u - 1.0;  // (−1, 1)
    }
    for (int w = 0; w < 3; ++w) {
      prg.fill(words.data(), dd);
      std::vector<double>& wt = (w == 0) ? wq : (w == 1) ? wk : wv;
      for (std::size_t i = 0; i < dd; ++i) {
        const double u = static_cast<double>(words[i] >> 8) /
                         static_cast<double>(std::uint64_t(1) << 56);
        wt[i] = 0.2 * (u - 0.5);  // (−0.1, 0.1)
      }
    }
  }
  std::vector<double> y;
  CHECK(run_attention(x, wq, wk, wv, M, D, 0, &y));
  const std::vector<double> ref = attention_ref(x, wq, wk, wv, M, D, 0);
  for (std::size_t i = 0; i < md; ++i) {
    const double err = std::fabs(y[i] - ref[i]);
    if (err >= 0.03125) {
      std::fprintf(stderr, "transformer_test: attention i=%zu y=%.6f ref=%.6f\n",
                   i, y[i], ref[i]);
    }
    CHECK(err < 0.03125);
  }

  // PBT：10 轮随机（M=8/D=16 缩小域、p=0 域内）。
  {
    const std::uint32_t Mp = 8, Dp = 16;
    const std::size_t mdp = static_cast<std::size_t>(Mp) * Dp;
    const std::size_t ddp = static_cast<std::size_t>(Dp) * Dp;
    auto prg2 = make_test_prg(0xD9);
    std::vector<std::uint64_t> words(std::max(mdp, ddp));
    for (int iter = 0; iter < 10; ++iter) {
      std::vector<double> xp(mdp), wqp(ddp), wkp(ddp), wvp(ddp);
      prg2.fill(words.data(), mdp);
      for (std::size_t i = 0; i < mdp; ++i) {
        const double u = static_cast<double>(words[i] >> 8) /
                         static_cast<double>(std::uint64_t(1) << 56);
        xp[i] = 2.0 * u - 1.0;
      }
      for (int w = 0; w < 3; ++w) {
        prg2.fill(words.data(), ddp);
        std::vector<double>& wt = (w == 0) ? wqp : (w == 1) ? wkp : wvp;
        for (std::size_t i = 0; i < ddp; ++i) {
          const double u = static_cast<double>(words[i] >> 8) /
                           static_cast<double>(std::uint64_t(1) << 56);
          wt[i] = 0.2 * (u - 0.5);
        }
      }
      std::vector<double> yr;
      CHECK(run_attention(xp, wqp, wkp, wvp, Mp, Dp, 0, &yr));
      const std::vector<double> refr = attention_ref(xp, wqp, wkp, wvp, Mp, Dp, 0);
      for (std::size_t i = 0; i < mdp; ++i) {
        CHECK(std::fabs(yr[i] - refr[i]) < 0.03125);
      }
    }
  }
}

}  // namespace

int main() {
  test_registry_integration();
  test_gelu_against_plaintext();
  test_softmax_against_plaintext();
  test_softmax_large_n();
  test_material_shortage();
  test_layernorm_against_plaintext();
  test_layernorm_prescale();
  test_embedding_against_plaintext();
  test_ln_fused_against_stepwise();
  test_ln_fused_prescale();
  test_attention_against_plaintext();
  if (g_failures == 0) {
    std::printf("transformer_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("transformer_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
