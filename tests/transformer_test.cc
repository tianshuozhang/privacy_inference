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
// 4. 物料短缺错误路径（kMaterialShortage）：gelu/softmax 各一（无 triple 物料）。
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
#include "ops/transformer/gelu.h"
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
#include "ops/backends/ot/gelu_ot.h"
#include "ops/backends/ot/softmax_ot.h"

using namespace sharea;
using sharea::ops::SecureGELU;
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

}  // namespace

int main() {
  test_registry_integration();
  test_gelu_against_plaintext();
  test_softmax_against_plaintext();
  test_material_shortage();
  if (g_failures == 0) {
    std::printf("transformer_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("transformer_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
