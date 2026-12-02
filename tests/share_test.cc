// tests/share_test.cc —— share 模块测试（development-plan.md §6.1-5、coding-standard §8）
//
// 独立 assert main 风格（GoogleTest 不引入，任务约束）。
// 覆盖：
// 1. PBT 核心属性（§8.4）：任意 x，两份份额之和（模 2^64）== x（1000 次，
//    mask 由固定种子 Prg 生成——测试不受 share 零 crypto 依赖限制，可复现）；
// 2. 加法/数乘对拍明文（int64 环语义，1000 次）；
// 3. 截断（受限域概率截断+显式修正）：双 Party 仿真（SimChannel + 每方独立
//    MaterialPool），1000 随机值全对——截断结果（本地 reveal）== 明文算术右移
//    （正确性定义：对 |x_signed| < 2^62 域，floor(x_signed / 2^s)，含负数；
//    域外回绕语义已在 truncation.h 文档化，不做属性断言）；
// 4. 量化 encode/decode 往返：headroom 内误差 < 2^-s；
// 5. 每层误差断言（任务要求，简化边界）：连续 5 次"乘 2^s + 截断回 s"链的
//    漂移（截断链误差有界；乘法协议误差 M2 kernel 时补——报告说明此边界）；
// 6. AuthLevel tag 编译期存在性（static_assert：concept 收 Plain/MacTag/ZkTag，
//    拒绝 int；AdditiveShare<Z64, Plain> 可实例化）。
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"  // 测试专用：固定种子 Prg 生成 mask/秘密（share 源文件不受此限）
#include "registry/material.h"
#include "runtime/channel.h"
#include "runtime/material.h"
#include "runtime/party.h"
#include "share/arithmetic.h"
#include "share/auth.h"
#include "share/quantize.h"
#include "share/truncation.h"
#include "utils/result.h"

using namespace sharea;
using sharea::AdditiveShareZ64Plain;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                     \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "share_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

// ---- 测试 PRG（固定种子，可复现；§4.3 测试专用随机）----
sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x53, 0x48, 0x41, 0x52, 0x45, 0x54, 0x45, 0x53,
                                 0x54, 0x00, 0x00, 0x00, static_cast<std::uint8_t>(domain),
                                 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// ---- 1. PBT：份额和重构 == x（§8.4 核心属性，1000 次）----
void test_pbt_share_reconstruct() {
  auto prg = make_test_prg(1);
  const std::size_t n = 8;
  std::vector<std::uint64_t> x(n), mask(n), prg_words(n);
  std::vector<std::uint64_t> share0(n), share1(n);
  for (int iter = 0; iter < 1000; ++iter) {
    prg.fill(prg_words.data(), n);  // 秘密 x 与 mask 都来自 PRG（一致性随机）
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = prg_words[i];
      mask[i] = prg_words[i] ^ 0x5a5a5a5a5a5a5a5aULL;  // mask 与 x 相关性不影
      // 响属性（任意 mask 都满足份额和 == x；异或扰动仅为引入变化）。
    }
    auto [sa, sb] = sharea::split_secret<Z64, Plain>(x.data(), mask.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      share0[i] = sa[i];
      share1[i] = sb[i];
    }
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环加法（测试内有意环绕）。
      CHECK(share0[i] + share1[i] == x[i]);
    }
  }
}

// ---- 2. 加法/数乘对拍明文（int64 环语义）----
void test_add_scalar_against_plaintext() {
  auto prg = make_test_prg(2);
  const std::size_t n = 8;
  std::vector<std::uint64_t> x(n), y(n), mask_x(n), mask_y(n), words(2 * n);
  for (int iter = 0; iter < 1000; ++iter) {
    prg.fill(words.data(), 2 * n);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = words[i];
      y[i] = words[n + i];
      mask_x[i] = words[i] ^ 0xa5a5a5a5a5a5a5a5ULL;
      mask_y[i] = words[n + i] ^ 0x0f0f0f0f0f0f0f0fULL;
    }
    auto [x0, x1] = sharea::split_secret<Z64, Plain>(x.data(), mask_x.data(), n);
    auto [y0, y1] = sharea::split_secret<Z64, Plain>(y.data(), mask_y.data(), n);

    // 加法：(x0+y0) + (x1+y1) == x+y（模 2^64）。
    AdditiveShareZ64Plain s0 = x0 + y0;
    AdditiveShareZ64Plain s1 = x1 + y1;
    // 数乘公开常数 c。
    const std::uint64_t c = 0x9e3779b97f4a7c15ULL;
    AdditiveShareZ64Plain m0 = x0.scale(c);
    AdditiveShareZ64Plain m1 = x1.scale(c);

    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环加/乘（测试内有意环绕）。
      CHECK(s0[i] + s1[i] == x[i] + y[i]);
      CHECK(m0[i] + m1[i] == x[i] * c);
    }
  }
}

// ---- 3. 截断：双 Party 仿真（SimChannel；每方独立 MaterialPool） ----
//
// 物料生成策略（受限域 ρ 契约的测试参考实现，truncation.h 物料契约）：
// ρ 均匀采样于 [-2^(62-s), 2^(62-s))：PRG 输出的高 (63-s) bits 有符号解释居中。

// 截断协议线程体：双方各一线程、SimChannel 互通（单进程仿真器形态，
// coding-standard §4.7 每协议配仿真测试）。
struct TruncThreadCtx {
  const AdditiveShareZ64Plain* in;
  AdditiveShareZ64Plain* out;
  Party* party;
  MaterialPool* pool;
  unsigned s;
};

void run_trunc_thread(TruncThreadCtx* ctx) {
  auto r = sharea::share::trunc_share(*ctx->in, ctx->s, *ctx->party, *ctx->pool);
  if (r.is_ok()) {
    *ctx->out = std::move(r.value());
  } else {
    std::abort();  // 测试内协议失败 = 测试失败（错误信息不打印——消息可能含公开元数据，安全；直接 abort 简单）
  }
}

void test_trunc_against_plaintext() {
  constexpr unsigned s = 14;
  auto prg = make_test_prg(3);
  const std::size_t n = 8;

  // 双 Party + SimChannel 对。
  auto ch_pair = make_sim_channel_pair();
  ThreadPool pool0(1);
  ThreadPool pool1(1);
  Party p0(Role::kServer, *ch_pair.first, pool0, 0);
  Party p1(Role::kClient, *ch_pair.second, pool1, 1);

  MaterialPool mat0, mat1;
  const MaterialTypeId mt = sharea::share::trunc_material_type(s);
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(n);
  sh.ndim = 1;

  // 1000 轮；每轮：采样 x（|x_signed| < 2^62）、拆分、生成受限域物料入双方池、
  // 双线程跑协议、本地 reveal 比对明文算术右移。
  std::vector<std::uint64_t> x(n), mask(n), words(n), rho(n), rho_mask(n);
  for (int iter = 0; iter < 1000; ++iter) {
    prg.fill(words.data(), n);
    const std::uint64_t kRange = std::uint64_t(1) << (63 - s);
    for (std::size_t i = 0; i < n; ++i) {
      // x：|x_signed| < 2^62 域内取值（62-bit 幅值 + 随机符号）。
      // 补码采样注记：负数 = 2^64 − mag（不是 MSB|mag——后者幅值是 2^63 − mag，
      // 越协议域；首轮实现即犯此错，NCS 复现修正）。
      const std::uint64_t mag = words[i] >> 2;  // 62-bit 幅值 < 2^62
      x[i] = (words[i] & 1) ? (0 - mag) : mag;  // 随机符号（环取负 = 2^64−mag）
      mask[i] = words[i] ^ 0x3c3c3c3c3c3c3c3cULL;
      // ρ：受限域 [-2^(62-s), 2^(62-s))：top (63-s) bits 居中。
      const std::uint64_t rho_top = words[i] >> (64 - (63 - s));
      rho[i] = rho_top - (kRange >> 1);
      rho_mask[i] = words[i] ^ 0x5a5a5a5a5a5a5a5aULL;
    }

    // 物料入双方池（数据 = ρ 的份额：ρ_i = ρ_mask/ρ−ρ_mask 简单拆分）。
    {
      MaterialHandle h0, h1;
      h0.type = mt;
      h0.shape = sh;
      h0.data.resize(n);
      h1.type = mt;
      h1.shape = sh;
      h1.data.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环加法（份额拆分，有意环绕）。
        h0.data[i] = rho[i] + rho_mask[i];
        h1.data[i] = 0 - rho_mask[i];
      }
      mat0.put(std::move(h0));
      mat1.put(std::move(h1));
    }

    auto [x0, x1] = sharea::split_secret<Z64, Plain>(x.data(), mask.data(), n);

    AdditiveShareZ64Plain y0, y1;
    TruncThreadCtx c0{&x0, &y0, &p0, &mat0, s};
    TruncThreadCtx c1{&x1, &y1, &p1, &mat1, s};
    std::thread t0(run_trunc_thread, &c0);
    std::thread t1(run_trunc_thread, &c1);
    t0.join();
    t1.join();

    // 本地 reveal（明文测试用）比对明文算术右移。
    AdditiveShareZ64Plain y = y0.reveal_local(y1);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t expect = sharea::share::arith_shift_public(x[i], s);
      CHECK(y[i] == expect);
    }
  }
}

// ---- 4. 量化 encode/decode 往返（headroom 内误差 < 2^-s） ----
void test_quantize_roundtrip() {
  auto prg = make_test_prg(4);
  const std::size_t n = 256;
  std::vector<double> words(n);
  std::vector<std::uint64_t> w(n);
  prg.fill(w.data(), n);
  // 域内实数：|x| < 2^48 ≈ 2.8e14（PRG 字映射：w>>16 是 [0, 2^48)，除以
  // 2^48 → [0,1)，居中 ×2e14 → ±1e14 ⊂ ±2^48——首轮实现误除 2^16，NCS 复现修正）。
  for (std::size_t i = 0; i < n; ++i) {
    words[i] = (static_cast<double>(w[i] >> 16) / 281474976710656.0 - 0.5) * 2e14;  // 2^48 = 281474976710656
  }
  auto enc = sharea::share::encode(std::span<const double>(words), 14);
  CHECK(enc.is_ok());
  std::vector<std::int64_t> fixed = std::move(enc.value());
  std::vector<double> back = sharea::share::decode(std::span<const std::int64_t>(fixed), 14);
  for (std::size_t i = 0; i < n; ++i) {
    CHECK(std::fabs(back[i] - words[i]) < std::ldexp(1.0, -14));
  }
  // headroom 拒绝路径：超域值报 kInvalidArgument。
  const double big[1] = {1e18};  // 1e18 * 2^14 超过 2^62
  auto rej = sharea::share::encode(std::span<const double>(big, 1), 14);
  CHECK(rej.is_err());
  CHECK(rej.error().code == SclErrorCode::kInvalidArgument);
}

// ---- 5. 每层误差断言（简化：截断链；乘法误差 M2 kernel 补——边界注记） ----
// 语义：模拟 5 层"乘 2^s（重缩放逼近）+ 截断回 s"链，断言漂移有界。
// 层内乘法以明文模拟（M1 无乘法 kernel）：层值 v ← trunc(v * 2^s / 2^s)——
// 恒等链不产生漂移（截断精确）；构造有损场景：v ← trunc(v + v/2^(s+k))。
void test_truncation_chain_error() {
  constexpr unsigned s = 14;
  auto prg = make_test_prg(5);
  const std::size_t n = 64;
  std::vector<std::uint64_t> w(n);
  prg.fill(w.data(), n);

  // 双 Party 基础设施（复用）。
  auto ch_pair = make_sim_channel_pair();
  ThreadPool pool0(1);
  ThreadPool pool1(1);
  Party p0(Role::kServer, *ch_pair.first, pool0, 0);
  Party p1(Role::kClient, *ch_pair.second, pool1, 1);
  MaterialPool mat0, mat1;
  const MaterialTypeId mt = sharea::share::trunc_material_type(s);

  // 初值：|v| < 2^56（链上 5 次乘 2^s 前的 headroom 域内起点）。
  std::vector<std::uint64_t> v(n);
  for (std::size_t i = 0; i < n; ++i) {
    v[i] = (w[i] >> 8);  // < 2^56，正数域
  }

  // 5 层链：每层"增长 1/4 + 截断回 s 位语义（除 2^s 后核对——直接对
  // 定点语义断言：值保持 s 位精度域内，层末绝对误差 < 2^s（1 ulp of s 位））。
  for (int layer = 0; layer < 5; ++layer) {
    // 层模拟：v * (1 + 1/16)（明文乘法模拟线性层；定点下 v += v >> 4）。
    std::vector<std::uint64_t> grown(n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环加法（定点增长项；v < 2^56 + 增长 < 2^60 域内）。
      grown[i] = v[i] + (v[i] >> 4);
    }
    // 截断回 s 位（协议）：物料的 ρ = 0（受限域含 0）+ mask 0 的一半份额：
    // 直接 put 一份全 0 份额到双方池（份额和 = 0 ∈ 受限域）。
    Shape sh;
    sh.dims[0] = static_cast<std::uint32_t>(n);
    sh.ndim = 1;
    {
      MaterialHandle h0, h1;
      h0.type = mt;
      h0.shape = sh;
      h0.data.resize(n, 0);
      h1.type = mt;
      h1.shape = sh;
      h1.data.resize(n, 0);
      mat0.put(std::move(h0));
      mat1.put(std::move(h1));
    }
    auto [g0, g1] = sharea::split_secret<Z64, Plain>(grown.data(), grown.data(), n);
    // 注：mask = x（自掩码拆分：份额 = (x+x, −x) = (2x mod 2^64, −x)，两份
    // 相加 == x 仍成立——split_secret 契约任意 mask 均有效，测试编排合法）。

    AdditiveShareZ64Plain y0, y1;
    TruncThreadCtx c0{&g0, &y0, &p0, &mat0, s};
    TruncThreadCtx c1{&g1, &y1, &p1, &mat1, s};
    std::thread t0(run_trunc_thread, &c0);
    std::thread t1(run_trunc_thread, &c1);
    t0.join();
    t1.join();
    AdditiveShareZ64Plain y = y0.reveal_local(y1);

    // 断言：截断 == 明文右移（精确），即链零漂移（截断链误差上界 0）；
    // 漂移断言改在"增长项舍入"上（v>>4 是精确移位，同样零漂移——全链精确）。
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t expect = sharea::share::arith_shift_public(grown[i], s);
      CHECK(y[i] == expect);
    }
    // 回读下一层初值：定点域管理（截断后的值再放大 2^s 回工作域——仅测试
    // 编排，非库语义）。
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环乘法（2^s 放大；层值 < 2^62 保证无越界环绕）。
      v[i] = y[i] << s;
    }
  }
}

}  // namespace

// ---- 6. AuthLevel tag 编译期存在性（static_assert 群）----
static_assert(sharea::AuthLevel<sharea::Plain> && sharea::AuthLevel<sharea::MacTag> &&
              sharea::AuthLevel<sharea::ZkTag>, "AuthLevel tags must satisfy the concept");
static_assert(!sharea::AuthLevel<int>, "int must not be an AuthLevel");
static_assert(sharea::RingT<sharea::Z64> && sharea::RingT<sharea::Z32>, "ring tags must satisfy RingT");
static_assert(!sharea::RingT<int>, "int must not be a ring tag");
static_assert(std::is_same_v<sharea::RingTraits<sharea::Z64>::Element, std::uint64_t>,
              "Z64 element type");
static_assert(sharea::RingTraits<sharea::Z64>::kBits == 64, "Z64 bits");

int main() {
  test_pbt_share_reconstruct();
  test_add_scalar_against_plaintext();
  test_trunc_against_plaintext();
  test_quantize_roundtrip();
  test_truncation_chain_error();
  if (g_failures == 0) {
    std::printf("share_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("share_test: FAIL (%d failures)\n", g_failures);
  return 1;
}

