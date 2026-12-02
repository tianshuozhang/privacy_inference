// tests/convert_test.cc —— edBits A↔B 转换 + 确定性截断测试
// （development-plan.md §6.3-6、coding-standard.md §8）
//
// 独立 assert main 风格（与 share_test.cc 一致，GoogleTest 不引入）。
// 覆盖：
// 1. A2B/B2A 往返一致性（PBT 100 随机值：A→B→A 恢复原值）；
// 2. 确定性截断对拍明文算术右移（含负数定点域，PBT 100 随机值）；
// 3. 两截断路线交叉对拍（同输入，概率 vs 确定性，headroom 域内结果一致）；
// 4. 微基准通信量对比（概率 vs 确定性，数字输出）。
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"
#include "registry/material.h"
#include "runtime/channel.h"
#include "runtime/material.h"
#include "runtime/party.h"
#include "share/arithmetic.h"
#include "share/boolean.h"
#include "share/convert.h"
#include "share/deterministic_truncation.h"
#include "share/truncation.h"
#include "utils/result.h"

using namespace sharea;
using sharea::AdditiveShareZ64Plain;
using sharea::BooleanSharePlain;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                     \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "convert_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

// ---- 测试 PRG（固定种子，可复现）----
sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x43, 0x4F, 0x4E, 0x56, 0x45, 0x52, 0x54, 0x54,
                                 0x45, 0x00, 0x00, 0x00, static_cast<std::uint8_t>(domain),
                                 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// ---- daBit 物料 dealer（生成两方一致的 daBit 对）----
// 每 daBit：bit b ∈ {0,1}；加法份额 <b>_A（两方和 = b mod 2^64，取 LSB）；
// Boolean 份额 <b>_B（两方 XOR = b）。
// data 布局（每方）：[<b>_A(0), <b>_B(0), <b>_A(1), <b>_B(1), ...]（2*n_bits）。
void dealer_put_dabits(MaterialPool& mat0, MaterialPool& mat1,
                       sharea::crypto::prg::Prg& prg, std::size_t n_bits) {
  const MaterialTypeId mt = sharea::share::dabit_material_type();
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(n_bits);
  sh.ndim = 1;
  std::vector<std::uint64_t> words(n_bits);
  prg.fill(words.data(), n_bits);
  MaterialHandle h0, h1;
  h0.type = mt;
  h0.shape = sh;
  h0.data.resize(2 * n_bits);
  h1.type = mt;
  h1.shape = sh;
  h1.data.resize(2 * n_bits);
  for (std::size_t i = 0; i < n_bits; ++i) {
    const std::uint64_t b = words[i] & 1ull;  // daBit bit ∈ {0,1}
    // 加法份额拆分：<b>_A0 + <b>_A1 = b (mod 2^64)。
    //   <b>_A0 = mask & 1, <b>_A1 = (b - mask) & 1（mod 2 取 LSB；但加法份额在
    //   Z_{2^64}，两方和 = mask + (b - mask) = b mod 2^64。取 mask 任意 64-bit）。
    // A 份额 mask 必须是 bit（∈ {0,1}）——否则 2^k * b_A 的高位干扰 c 的低位
    // （A2B 正确性要求 b_A ∈ {0,1}：2^k * b_A 只在第 k 位贡献，无进位污染）。
    const std::uint64_t a_mask = words[i] ^ 0x5a5a5a5a5a5a5a5aULL;  // Z_{2^64} 任意 mask（A2B 只取 LSB）
    const std::uint64_t b_A0 = a_mask;
    // SCL_WRAPAROUND: 环减法（份额拆分），有意环绕。
    const std::uint64_t b_A1 = b - a_mask;  // Z_{2^64} 标准加法份额拆分（和=b mod 2^64）
    // Boolean 份额拆分：<b>_B0 ⊕ <b>_B1 = b。
    const std::uint64_t b_B0 = (words[i] >> 2) & 1ull;
    const std::uint64_t b_B1 = b ^ b_B0;
    h0.data[2 * i] = b_A0;
    h0.data[2 * i + 1] = b_B0;
    h1.data[2 * i] = b_A1;
    h1.data[2 * i + 1] = b_B1;
  }
  mat0.put(std::move(h0));
  mat1.put(std::move(h1));
}

// ---- 截断物料 dealer（复用 share_test 模式，受限域 ρ）----
void dealer_put_trunc(MaterialPool& mat0, MaterialPool& mat1,
                      sharea::crypto::prg::Prg& prg, std::size_t n, unsigned s) {
  const MaterialTypeId mt = sharea::share::trunc_material_type(s);
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(n);
  sh.ndim = 1;
  const std::uint64_t range = std::uint64_t(1) << (63 - s);
  std::vector<std::uint64_t> words(n);
  prg.fill(words.data(), n);
  MaterialHandle h0, h1;
  h0.type = mt;
  h0.shape = sh;
  h0.data.resize(n);
  h1.type = mt;
  h1.shape = sh;
  h1.data.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t rho = (words[i] >> (64 - (63 - s))) - (range >> 1);
    const std::uint64_t mask = words[i] ^ 0x5a5a5a5a5a5a5a5aULL;
    // SCL_WRAPAROUND: 环加减法（份额拆分），有意环绕。
    h0.data[i] = rho + mask;
    h1.data[i] = 0 - mask;
  }
  mat0.put(std::move(h0));
  mat1.put(std::move(h1));
}

// ---- 协议线程体 ----
struct ConvertThreadCtx {
  const AdditiveShareZ64Plain* in;
  AdditiveShareZ64Plain* out_a;
  BooleanSharePlain* out_b;
  Party* party;
  MaterialPool* pool;
};

void run_a2b_thread(ConvertThreadCtx* ctx) {
  auto r = sharea::share::a2b(*ctx->in, *ctx->party, *ctx->pool);
  if (r.is_ok()) {
    *ctx->out_b = std::move(r.value());
  } else {
    std::fprintf(stderr, "a2b failed: %s\n", r.error().msg.c_str());
    std::abort();
  }
}

void run_b2a_thread(ConvertThreadCtx* ctx) {
  // b2a 用 in_b（需另设 ctx 字段或复用——简化：用独立 ctx）。
  auto r = sharea::share::b2a(*ctx->out_b, *ctx->party, *ctx->pool);
  if (r.is_ok()) {
    *ctx->out_a = std::move(r.value());
  } else {
    std::fprintf(stderr, "b2a failed: %s\n", r.error().msg.c_str());
    std::abort();
  }
}

struct DetTruncThreadCtx {
  const AdditiveShareZ64Plain* in;
  AdditiveShareZ64Plain* out;
  Party* party;
  MaterialPool* pool;
  unsigned s;
};

void run_det_trunc_thread(DetTruncThreadCtx* ctx) {
  auto r = sharea::share::deterministic_trunc_share(*ctx->in, ctx->s, *ctx->party,
                                                  *ctx->pool);
  if (r.is_ok()) {
    *ctx->out = std::move(r.value());
  } else {
    std::fprintf(stderr, "det_trunc failed: %s\n", r.error().msg.c_str());
    std::abort();
  }
}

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
    std::abort();
  }
}

// ---- 1. A2B/B2A 往返一致性（PBT 100 随机值）----
void test_a2b_b2a_roundtrip() {
  auto prg = make_test_prg(1);
  const std::size_t n = 4;  // 4 元素 × 64 bit = 256 daBit/方向
  constexpr std::size_t kIters = 100;

  auto ch_pair = make_sim_channel_pair();
  ThreadPool pool0(1), pool1(1);
  Party p0(Role::kServer, *ch_pair.first, pool0, 0);
  Party p1(Role::kClient, *ch_pair.second, pool1, 1);
  MaterialPool mat0, mat1;

  std::vector<std::uint64_t> x(n), mask(n), words(n);
  for (std::size_t iter = 0; iter < kIters; ++iter) {
    prg.fill(words.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = words[i];
      mask[i] = words[i] ^ 0x3c3c3c3c3c3c3c3cULL;
    }
    auto [x0, x1] = sharea::split_secret<Z64, Plain>(x.data(), mask.data(), n);

    // A2B 物料：n*64 daBit 入双方池。
    dealer_put_dabits(mat0, mat1, prg, n * 64);

    BooleanSharePlain b0, b1;
    ConvertThreadCtx c0{&x0, nullptr, &b0, &p0, &mat0};
    ConvertThreadCtx c1{&x1, nullptr, &b1, &p1, &mat1};
    std::thread t0(run_a2b_thread, &c0);
    std::thread t1(run_a2b_thread, &c1);
    t0.join();
    t1.join();

    // B2A 也需要 daBit 物料（逐位转换，与 A2B 对称）
    dealer_put_dabits(mat0, mat1, prg, n * 64);
    // B2A：零物料零通信（Z_2 ⊂ Z_{2^64}，Boolean 份额即加法份额）。
    AdditiveShareZ64Plain r0, r1;
    ConvertThreadCtx d0{nullptr, &r0, &b0, &p0, &mat0};
    ConvertThreadCtx d1{nullptr, &r1, &b1, &p1, &mat1};
    std::thread t2(run_b2a_thread, &d0);
    std::thread t3(run_b2a_thread, &d1);
    t2.join();
    t3.join();

    // 本地 reveal：A→B→A 恢复原值。
    AdditiveShareZ64Plain rec = r0.reveal_local(r1);
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(rec[i] == x[i]);
    }
  }
}

// ---- 2. 确定性截断对拍明文算术右移（含负数定点域，PBT 100 随机值）----
void test_det_trunc_against_plaintext() {
  constexpr unsigned s = 14;
  auto prg = make_test_prg(2);
  const std::size_t n = 4;
  constexpr std::size_t kIters = 100;

  auto ch_pair = make_sim_channel_pair();
  ThreadPool pool0(1), pool1(1);
  Party p0(Role::kServer, *ch_pair.first, pool0, 0);
  Party p1(Role::kClient, *ch_pair.second, pool1, 1);
  MaterialPool mat0, mat1;

  std::vector<std::uint64_t> x(n), mask(n), words(n);
  for (std::size_t iter = 0; iter < kIters; ++iter) {
    prg.fill(words.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      // |x_signed| < 2^62 域（headroom），含负数定点值。
      const std::uint64_t mag = words[i] >> 2;        // 62-bit 幅值
      x[i] = (words[i] & 1) ? (0 - mag) : mag;        // 随机符号（补码取负）
      mask[i] = words[i] ^ 0x3c3c3c3c3c3c3c3cULL;
    }
    auto [x0, x1] = sharea::split_secret<Z64, Plain>(x.data(), mask.data(), n);

    // 确定性截断物料：仅 A2B n*64 daBit（B2A 零物料零通信）。
    dealer_put_dabits(mat0, mat1, prg, n * 64);
    dealer_put_dabits(mat0, mat1, prg, n * 64);  // B2A 第二批（det_trunc 内 A2B+B2A 各消耗一批）

    AdditiveShareZ64Plain y0, y1;
    DetTruncThreadCtx c0{&x0, &y0, &p0, &mat0, s};
    DetTruncThreadCtx c1{&x1, &y1, &p1, &mat1, s};
    std::thread t0(run_det_trunc_thread, &c0);
    std::thread t1(run_det_trunc_thread, &c1);
    t0.join();
    t1.join();

    AdditiveShareZ64Plain y = y0.reveal_local(y1);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t expect = sharea::share::arith_shift_public(x[i], s);
      CHECK(y[i] == expect);
    }
  }
}

// ---- 3. 两截断路线交叉对拍（同输入，概率 vs 确定性，headroom 域内一致）----
void test_cross_trunc_consistency() {
  constexpr unsigned s = 14;
  auto prg = make_test_prg(3);
  const std::size_t n = 4;
  constexpr std::size_t kIters = 50;

  auto ch_pair = make_sim_channel_pair();
  ThreadPool pool0(1), pool1(1);
  Party p0(Role::kServer, *ch_pair.first, pool0, 0);
  Party p1(Role::kClient, *ch_pair.second, pool1, 1);
  MaterialPool mat0, mat1;

  std::vector<std::uint64_t> x(n), mask(n), words(n);
  for (std::size_t iter = 0; iter < kIters; ++iter) {
    prg.fill(words.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t mag = words[i] >> 2;  // 62-bit 幅值
      x[i] = (words[i] & 1) ? (0 - mag) : mag;
      mask[i] = words[i] ^ 0x3c3c3c3c3c3c3c3cULL;
    }
    auto [x0, x1] = sharea::split_secret<Z64, Plain>(x.data(), mask.data(), n);

    // 概率截断物料（受限域 ρ）+ 确定性截断物料（仅 A2B daBit；B2A 零物料）。
    dealer_put_trunc(mat0, mat1, prg, n, s);
    dealer_put_dabits(mat0, mat1, prg, n * 64);

    dealer_put_dabits(mat0, mat1, prg, n * 64);  // B2A 第二批（det_trunc 内 A2B+B2A 各消耗一批）
    AdditiveShareZ64Plain p_y0, p_y1, d_y0, d_y1;
    TruncThreadCtx pc0{&x0, &p_y0, &p0, &mat0, s};
    TruncThreadCtx pc1{&x1, &p_y1, &p1, &mat1, s};
    std::thread t0(run_trunc_thread, &pc0);
    std::thread t1(run_trunc_thread, &pc1);
    t0.join();
    t1.join();

    DetTruncThreadCtx dc0{&x0, &d_y0, &p0, &mat0, s};
    DetTruncThreadCtx dc1{&x1, &d_y1, &p1, &mat1, s};
    std::thread t2(run_det_trunc_thread, &dc0);
    std::thread t3(run_det_trunc_thread, &dc1);
    t2.join();
    t3.join();

    AdditiveShareZ64Plain py = p_y0.reveal_local(p_y1);
    AdditiveShareZ64Plain dy = d_y0.reveal_local(d_y1);
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(py[i] == dy[i]);
    }
  }
}

// ---- 4. 微基准通信量对比（概率 vs 确定性，数字输出）----
void test_bench_communication() {
  constexpr unsigned s = 14;
  const std::size_t n = 16;  // 16 元素（典型 batch）

  // 概率截断通信量。
  {
    auto ch_pair = make_sim_channel_pair();
    ThreadPool pool0(1), pool1(1);
    Party p0(Role::kServer, *ch_pair.first, pool0, 0);
    Party p1(Role::kClient, *ch_pair.second, pool1, 1);
    MaterialPool mat0, mat1;
    auto prg = make_test_prg(4);
    dealer_put_trunc(mat0, mat1, prg, n, s);

    std::vector<std::uint64_t> x(n, 0x1000), mask(n);
    prg.fill(mask.data(), n);
    auto [x0, x1] = sharea::split_secret<Z64, Plain>(x.data(), mask.data(), n);

    AdditiveShareZ64Plain y0, y1;
    TruncThreadCtx c0{&x0, &y0, &p0, &mat0, s};
    TruncThreadCtx c1{&x1, &y1, &p1, &mat1, s};
    std::thread t0(run_trunc_thread, &c0);
    std::thread t1(run_trunc_thread, &c1);
    t0.join();
    t1.join();

    const std::uint64_t sent0 = ch_pair.first->bytes_sent();
    const std::uint64_t sent1 = ch_pair.second->bytes_sent();
    const std::uint64_t total = sent0 + sent1;
    std::printf("[bench] probabilistic trunc (n=%zu, s=%u): bytes_sent=%llu "
                "(p0=%llu, p1=%llu), rounds=1\n",
                n, s, static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(sent0),
                static_cast<unsigned long long>(sent1));
    // 预期：n*8 字节双向 = 2*n*8 = 256 字节（n=16）。
    CHECK(total == 2 * n * sizeof(std::uint64_t));
  }

  // 确定性截断通信量。
  {
    auto ch_pair = make_sim_channel_pair();
    ThreadPool pool0(1), pool1(1);
    Party p0(Role::kServer, *ch_pair.first, pool0, 0);
    Party p1(Role::kClient, *ch_pair.second, pool1, 1);
    MaterialPool mat0, mat1;
    auto prg = make_test_prg(5);
    // 仅 A2B n*64 daBit（B2A 零物料零通信）。
    dealer_put_dabits(mat0, mat1, prg, n * 64);
    dealer_put_dabits(mat0, mat1, prg, n * 64);  // B2A 第二批（det_trunc 内 A2B+B2A 各消耗一批）

    std::vector<std::uint64_t> x(n, 0x1000), mask(n);
    prg.fill(mask.data(), n);
    auto [x0, x1] = sharea::split_secret<Z64, Plain>(x.data(), mask.data(), n);

    AdditiveShareZ64Plain y0, y1;
    DetTruncThreadCtx c0{&x0, &y0, &p0, &mat0, s};
    DetTruncThreadCtx c1{&x1, &y1, &p1, &mat1, s};
    std::thread t0(run_det_trunc_thread, &c0);
    std::thread t1(run_det_trunc_thread, &c1);
    t0.join();
    t1.join();

    const std::uint64_t sent0 = ch_pair.first->bytes_sent();
    const std::uint64_t sent1 = ch_pair.second->bytes_sent();
    const std::uint64_t total = sent0 + sent1;
    std::printf("[bench] deterministic trunc (n=%zu, s=%u): bytes_sent=%llu "
                "(p0=%llu, p1=%llu), rounds=2 (A2B + B2A 各 1 轮)\n",
                n, s, static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(sent0),
                static_cast<unsigned long long>(sent1));
    // 预期：A2B 1 轮 n*64*8 = 每方 n*64*8 字节；双向 total = 2*n*64*8 = 16384（n=16）。
    CHECK(total == 4 * n * 64 * sizeof(std::uint64_t));  // A2B+B2A 各 1 轮 n*64*8 双向
  }
}

}  // namespace

int main() {
  test_a2b_b2a_roundtrip();
  test_det_trunc_against_plaintext();
  test_cross_trunc_consistency();
  test_bench_communication();
  if (g_failures == 0) {
    std::printf("convert_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("convert_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
