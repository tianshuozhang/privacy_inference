// tests/he_test.cc —— M2-6.3-2 HE(BFV) 封装层测试（development-plan.md §6.3-2；
// coding-standard.md §8；验证三层门之第一/二层：单点正确性 + 协议语义）
//
// 覆盖（任务书验收标准）：
// 1. 单密文加解密往返（encrypt_row → 解密域内非正式 decrypt——经
//    matmul_row(K=1 恒等 W) 通道验证：单密文乘单位明文的峰取数）；
//    直接路径：z64 探针同款（K=2 乘 [0,1] 平移峰）——本测试用恒等 W；
// 2. 密文×明文小矩阵对拍明文（exact-match：正/负值混合内积）；
// 3. 参数选择器边界（choose_plain_bits/choose_params：K 与 Tp 联动扩展、
//    超 56 上限拒绝、非 2 幂 K 的 ceil 修正——审计修复回归）；
// 4. 定点链（he matmul 后 trunc——与 matmul_ot 定点语义对齐）在
//    ops 层（tests/ops_test.cc matmul-he 组）——本文件只测 crypto 层；
// 5. 掩码份额语义（matmul_row + decrypt_row 双侧：client 消掩码后 =
//    精确内积；server 份额 = −m_j；两侧合成 = 精确内积 mod 2^64）；
// 6. 列分批（plan_columns 多批场景：n_cols > max_columns 拆批）。
//
// 形式：独立 assert main（GoogleTest 不引入，任务约束）；固定种子 Prg。
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "crypto/he/he_bfv.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"

using namespace sharea::crypto::he;
using sharea::Status;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "he_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                \
    }                                                                              \
  } while (0)

// 测试 PRG（固定种子；域区分各用例——掩码种子用）。
sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x48, 0x45, 0x54, 0x45, 0x53, 0x54, 0x21, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

void make_seed(sharea::crypto::prg::Prg& prg, std::uint8_t out[16]) {
  std::uint64_t w[2];
  prg.fill(w, 2);
  std::memcpy(out, w, 16);
}

// ---- 1/2/5. 单密文往返 + 小矩阵对拍 + 掩码份额语义 ----
// 双侧 HeContext（client keygen + server from_public_only）→ x 行加密 →
// server matmul_row（W 有界）→ client decrypt_row（掩码消除）→ 对拍明文
// 内积；server 份额 + client 份额 = 精确内积（Z64）。
void test_matmul_row_vs_plaintext() {
  constexpr std::size_t K = 8, NC = 5;
  // 值域：val_bits=20 契约（|x|,|W| < 2^20）；正负混合。
  auto prg = make_test_prg(0xE1);
  std::vector<std::int64_t> x(K), w(K * NC);
  std::vector<std::uint64_t> words(64);
  prg.fill(words.data(), 64);
  for (std::size_t i = 0; i < K; ++i) {
    const std::uint64_t mag = words[i] >> 44;  // 20-bit
    x[i] = (words[i] & 1) ? -static_cast<std::int64_t>(mag) : static_cast<std::int64_t>(mag);
  }
  for (std::size_t i = 0; i < K * NC; ++i) {
    const std::uint64_t mag = words[(i + 29) % 64] >> 44;
    w[i] = ((words[(i + 29) % 64] & 2) != 0) ? -static_cast<std::int64_t>(mag)
                                              : static_cast<std::int64_t>(mag);
  }
  // 明文 oracle（|Σ| ≤ 8·2^40·20?? 不——|x·w| ≤ 2^20·2^20·8 < 2^43 headroom）。
  std::vector<std::int64_t> expect(NC);
  for (std::size_t j = 0; j < NC; ++j) {
    std::int64_t acc = 0;
    for (std::size_t kk = 0; kk < K; ++kk) {
      acc += x[kk] * w[kk * NC + j];
    }
    expect[j] = acc;
  }

  auto params_r = choose_params(K, 20);
  CHECK(params_r.is_ok());
  const HeParams params = params_r.value();
  CHECK(params.plain_bits == 2 * 20 + 2 + ceil_log2_k(K));  // 42 + 3 = 45
  CHECK(params.poly_degree == 16384);  // Tp ∈ (40,56]（45 > 40）

  std::uint8_t seed[16];
  make_seed(prg, seed);

  HeContext client, server;
  CHECK(client.keygen(params, seed).is_ok());
  auto pk = client.export_public_key();
  CHECK(pk.is_ok());
  CHECK(server.from_public_only(params, pk.value(), seed).is_ok());
  CHECK(client.has_secret_key());
  CHECK(!server.has_secret_key());

  // x 加密（单密文往返经 K=1 恒等 W 在 test_identity_path 覆盖；此处全行）。
  auto ct = client.encrypt_row(x.data(), K);
  CHECK(ct.is_ok());

  // server 同态乘 + 掩码。
  std::vector<HeBytes> out_cts;
  std::vector<std::uint64_t> mask_share;
  CHECK(server.matmul_row(ct.value(), w.data(), K, NC, seed, &out_cts,
                          &mask_share)
            .is_ok());
  CHECK(out_cts.size() == 1);  // NC=5 ≤ max_columns（16384 域下 (N-K)/(2K) 上限内）
  CHECK(mask_share.size() == NC);

  // client 解密（掩码消除）→ 精确内积（client 份额）。
  auto yrow = client.decrypt_row(out_cts, NC, seed);
  CHECK(yrow.is_ok());

  // server 份额：HE 模型下 server 无 x 份额（client 加密完整 x——
  // HE 协议单方输入语义），server y 份额 = mask_share（−m_j）。
  // 份额合成：client p_j（含掩码）+ server −m_j = Σ = x·W ✓。
  for (std::size_t j = 0; j < NC; ++j) {
    // SCL_WRAPAROUND: 环加法（份额合成），有意环绕。
    const std::uint64_t total = yrow.value()[j] + mask_share[j];
    CHECK(total == static_cast<std::uint64_t>(expect[j]));
  }
}

// ---- 1. 单密文加解密往返（恒等 W：K=1、W=[[1]]，峰 = 单系数）----
void test_identity_path() {
  constexpr std::size_t K = 1;
  auto params_r = choose_params(K, 20);
  CHECK(params_r.is_ok());
  const HeParams params = params_r.value();
  CHECK(params.plain_bits == 2 * 20 + 2 + 0);  // 42（ceil_log2_k(1)=0）
  CHECK(params.poly_degree == 16384);          // Tp=42 ∈ (40,56] → N=16384

  auto prg = make_test_prg(0xE2);
  std::uint8_t seed[16];
  make_seed(prg, seed);

  HeContext client, server;
  CHECK(client.keygen(params, seed).is_ok());
  auto pk = client.export_public_key();
  CHECK(pk.is_ok());
  CHECK(server.from_public_only(params, pk.value(), seed).is_ok());

  // x = [123456789]（正）与 [-987654321]（负——mod-t 补码往返）。
  for (std::int64_t xv : {std::int64_t(123456789), std::int64_t(-987654321)}) {
    const std::int64_t row[1] = {xv};
    auto ct = client.encrypt_row(row, K);
    CHECK(ct.is_ok());
    // W = [[1]]：Σ = x·1 = x（恒等）。
    const std::int64_t w[1] = {1};
    std::vector<HeBytes> out_cts;
    std::vector<std::uint64_t> mask_share;
    CHECK(server.matmul_row(ct.value(), w, K, 1, seed, &out_cts, &mask_share).is_ok());
    auto yrow = client.decrypt_row(out_cts, 1, seed);
    CHECK(yrow.is_ok());
    // p_j（含掩码）+ mask_share（−m_j）= Σ = x·W = xv（恒等 W=[[1]]；
    // server 无 x 份额——local_prod=0，份额合成 = p_j + mask_share）。
    // SCL_WRAPAROUND: 环加法（份额合成），有意环绕。
    CHECK(yrow.value()[0] + mask_share[0] == static_cast<std::uint64_t>(xv));
  }
}

// ---- 3. 参数选择器边界 ----
void test_choose_params_boundaries() {
  // 联动表：Tp = 2·V + 2 + ceil(log2 K)；N 由 Tp（≤40 → 8192、>40 → 16384）。
  struct Case { std::size_t k; unsigned vb; unsigned tp; std::size_t n; };
  const Case cases[] = {
      {1, 20, 42, 16384},     // 40+2+0 = 42
      {64, 20, 48, 16384},    // 40+2+6 = 48
      {1024, 20, 52, 16384},  // 40+2+10 = 52
      {4096, 20, 54, 16384},  // 40+2+12 = 54
      {4, 15, 34, 8192},      // 30+2+2 = 34 ≤ 40
      {64, 18, 44, 16384},    // 36+2+6 = 44 > 40
      {65, 18, 45, 16384},    // 非 2 幂 K：ceil(log2 65)=7 → 36+2+7 = 45
                              // （审计修复回归：旧实现计 6 → Tp=44 低估 base）
  };
  for (const auto& c : cases) {
    auto r = choose_params(c.k, c.vb);
    CHECK(r.is_ok());
    if (r.is_ok()) {
      CHECK(r.value().plain_bits == c.tp);
      CHECK(r.value().poly_degree == c.n);
      CHECK(r.value().k_row == c.k);
      CHECK(r.value().valid());
    }
  }
  // ceil_log2_k 直接断言（审计修复核心：非 2 幂）。
  CHECK(ceil_log2_k(1) == 0);
  CHECK(ceil_log2_k(2) == 1);
  CHECK(ceil_log2_k(3) == 2);
  CHECK(ceil_log2_k(4) == 2);
  CHECK(ceil_log2_k(5) == 3);
  CHECK(ceil_log2_k(64) == 6);
  CHECK(ceil_log2_k(65) == 7);
  CHECK(ceil_log2_k(1024) == 10);
  CHECK(ceil_log2_k(1025) == 11);

  // 上限拒绝：K=4096、val_bits=21 → 42+2+12 = 56 边界内；22 → 58 拒绝。
  CHECK(choose_plain_bits(4096, 21).is_ok());
  CHECK(choose_plain_bits(4096, 21).value() == 56);
  CHECK(choose_plain_bits(4096, 22).is_err());
  CHECK(choose_plain_bits(0, 20).is_err());
  // K 超打包上限（k > N/4）：Tp=54 → N=16384 → k ≤ 4096；k=8192 拒绝。
  CHECK(choose_params(8192, 20).is_err());
}

// ---- 6. 列分批：NC > max_columns 多批场景 ----
void test_column_batches() {
  // val_bits=16 → Tp = 32+2+2 = 36（>32 有效域；N=8192）。
  auto params_r = choose_params(4, 16);
  CHECK(params_r.is_ok());
  const HeParams params = params_r.value();
  CHECK(params.poly_degree == 8192);  // Tp=36 ≤ 40
  // max_columns = (N-K)/(2K)：N=8192、K=4 → (8192-4)/8 = 1023.
  const std::size_t cap = max_columns(params);
  CHECK(cap >= 1023);
  // NC = cap + 3 → 2 批（批宽 ceil((cap+3)/2)）。
  const std::size_t nc = cap + 3;
  const ColumnBatchPlan plan = plan_columns(params, nc);
  CHECK(plan.batches == 2);
  CHECK(plan.cols <= cap);
  CHECK(plan.cols * plan.batches >= nc);

  // 端到端多批对拍（K=4、NC=cap+3——大批 NC 密文解密成本可控：单行）。
  auto prg = make_test_prg(0xE3);
  std::vector<std::int64_t> x = {3, -5, 7, -9};
  std::vector<std::int64_t> w(4 * nc);
  std::vector<std::uint64_t> words(256);
  for (unsigned blk = 0; blk * 256 < 4 * nc; ++blk) {
    prg.fill(words.data(), 256);
    for (std::size_t i = 0; i < 256 && blk * 256 + i < w.size(); ++i) {
      const std::uint64_t mag = words[i] >> 48;  // 16-bit（val_bits=16 域）
      w[blk * 256 + i] =
          (words[i] & 1) ? -static_cast<std::int64_t>(mag) : static_cast<std::int64_t>(mag);
    }
  }
  std::vector<std::int64_t> expect(nc);
  for (std::size_t j = 0; j < nc; ++j) {
    std::int64_t acc = 0;
    for (std::size_t kk = 0; kk < 4; ++kk) {
      acc += x[kk] * w[kk * nc + j];
    }
    expect[j] = acc;
  }

  std::uint8_t seed[16];
  make_seed(prg, seed);
  HeContext client, server;
  CHECK(client.keygen(params, seed).is_ok());
  auto pk = client.export_public_key();
  CHECK(pk.is_ok());
  CHECK(server.from_public_only(params, pk.value(), seed).is_ok());

  auto ct = client.encrypt_row(x.data(), 4);
  CHECK(ct.is_ok());
  std::vector<HeBytes> out_cts;
  std::vector<std::uint64_t> mask_share;
  CHECK(server.matmul_row(ct.value(), w.data(), 4, nc, seed, &out_cts, &mask_share).is_ok());
  CHECK(out_cts.size() == plan.batches);
  auto yrow = client.decrypt_row(out_cts, nc, seed);
  CHECK(yrow.is_ok());
  for (std::size_t j = 0; j < nc; ++j) {
    // HE 单方输入模型（同 test_matmul_row_vs_plaintext）：client 加密完整 x，
    // server 无 x 份额——server y 份额 = mask_share（−m_j）。
    // SCL_WRAPAROUND: 环加法（份额合成），有意环绕。
    const std::uint64_t total = yrow.value()[j] + mask_share[j];
    CHECK(total == static_cast<std::uint64_t>(expect[j]));
  }
}

}  // namespace

int main() {
  test_choose_params_boundaries();
  test_identity_path();
  test_matmul_row_vs_plaintext();
  test_column_batches();
  if (g_failures == 0) {
    std::printf("he_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("he_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
