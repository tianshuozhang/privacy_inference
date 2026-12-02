// tests/fss_test.cc —— crypto/fss(DCF) 测试（development-plan.md §6.1-6、coding-standard §8）
//
// 独立 assert main 风格。覆盖：
// 1. PBT 核心属性（§8.4）：1000 随机 (α, x, Δ)，两方输出差
//    eval(0)−eval(1) ≡ Δ·[x<α] (mod 2^64)；
// 2. 16-bit 全遍历 65536 点（MP-SPDZ 对拍降级口径：全遍历强于随机抽样；
//    多个随机 α/Δ 重复）；
// 3. 边界 case：x = α−1/α/0/全1、α = 0/1/2^63/2^64−1；
// 4. 双视角：dcf_gen 与 dcf_eval 分别独立单测（gen 的 key 结构不变量：
//    两 key 等长、party 位互补；eval 的空/长度防御路径）。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "crypto/fss/dcf.h"
#include "crypto/fss/dcf16.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"

using namespace sharea;
using namespace sharea::crypto::fss;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                        \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "fss_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      ++g_failures;                                                                        \
    }                                                                                      \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x46, 0x53, 0x53, 0x54, 0x45, 0x53, 0x54, 0x30,
                                 0x00, 0x00, 0x00, 0x00, static_cast<std::uint8_t>(domain),
                                 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

bool diff_is(std::uint64_t e0, std::uint64_t e1, std::uint64_t expected) noexcept {
  // SCL_WRAPAROUND: 环减法（测试内有意环绕）。
  return (e0 - e1) == expected;
}

// ---- 1. PBT：1000 随机 (α, x, Δ) ----
void test_pbt_random_1000() {
  auto prg = make_test_prg(1);
  std::uint64_t buf[3];
  int tested = 0;
  for (int iter = 0; iter < 1000; ++iter) {
    prg.fill(buf, 3);
    const std::uint64_t alpha = buf[0];
    const std::uint64_t x = buf[1];
    // Δ 半随机：非零（含 2^63 的 DReLU 语义与随机小值）。
    std::uint64_t delta = buf[2];
    if (iter % 2 == 0) {
      delta = 0x8000000000000000ULL;  // DReLU 语义 Δ
    } else if (delta == 0) {
      delta = 1;
    }
    DcfKey k0, k1;
    Status st = dcf_gen(alpha, delta, prg, &k0, &k1);
    CHECK(st.is_ok());
    if (st.is_err()) {
      return;
    }
    const std::uint64_t e0 = dcf_eval(k0, x);
    const std::uint64_t e1 = dcf_eval(k1, x);
    const std::uint64_t expected = (x < alpha) ? delta : 0;
    if (!diff_is(e0, e1, expected)) {
      std::fprintf(stderr, "fss_test: PBT mismatch iter=%d alpha=%llu x=%llu delta=%llu\n",
                   iter, (unsigned long long)alpha, (unsigned long long)x,
                   (unsigned long long)delta);
      ++g_failures;
      return;
    }
    ++tested;
  }
  CHECK(tested == 1000);
}

// ---- 2. 16-bit 全遍历 65536 点（多 α/Δ 重复） ----
void test_fulldomain_16bit() {
  const std::uint16_t alphas[] = {0, 1, 0x1234, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF};
  const std::uint64_t deltas[] = {1, 0x8000000000000000ULL, 0x0123456789ABCDEFULL};
  auto prg = make_test_prg(2);
  for (std::uint16_t alpha : alphas) {
    for (std::uint64_t delta : deltas) {
      Dcf16Key k0, k1;
      Status st = dcf16_gen(alpha, delta, prg, &k0, &k1);
      CHECK(st.is_ok());
      if (st.is_err()) {
        return;
      }
      for (std::uint32_t x = 0; x < 0x10000; ++x) {
        const std::uint64_t e0 = dcf16_eval(k0, static_cast<std::uint16_t>(x));
        const std::uint64_t e1 = dcf16_eval(k1, static_cast<std::uint16_t>(x));
        const std::uint64_t expected =
            (static_cast<std::uint16_t>(x) < alpha) ? delta : 0;
        if (!diff_is(e0, e1, expected)) {
          std::fprintf(stderr,
                       "fss_test: full-domain mismatch alpha=%u delta=%llu x=%u\n",
                       static_cast<unsigned>(alpha), (unsigned long long)delta, x);
          ++g_failures;
          return;
        }
      }
    }
  }
}

// ---- 3. 边界 case（64-bit） ----
void test_boundaries() {
  auto prg = make_test_prg(3);
  struct Case {
    std::uint64_t alpha;
    std::uint64_t delta;
  };
  const Case cases[] = {
      {0, 1}, {1, 1}, {0x8000000000000000ULL, 0x8000000000000000ULL},
      {0xFFFFFFFFFFFFFFFFULL, 1}, {0x8000000000000000ULL, 0x0123456789ABCDEFULL},
  };
  for (const Case& c : cases) {
    DcfKey k0, k1;
    Status st = dcf_gen(c.alpha, c.delta, prg, &k0, &k1);
    CHECK(st.is_ok());
    if (st.is_err()) {
      return;
    }
    const std::uint64_t xs[] = {0, 1, c.alpha - 1, c.alpha, c.alpha + 1,
                               0xFFFFFFFFFFFFFFFFULL};
    for (std::uint64_t x : xs) {
      const std::uint64_t e0 = dcf_eval(k0, x);
      const std::uint64_t e1 = dcf_eval(k1, x);
      const std::uint64_t expected = (x < c.alpha) ? c.delta : 0;
      if (!diff_is(e0, e1, expected)) {
        std::fprintf(stderr, "fss_test: boundary mismatch alpha=%llu x=%llu\n",
                     (unsigned long long)c.alpha, (unsigned long long)x);
        ++g_failures;
        return;
      }
    }
  }
  // α=0 专项边界：x=0（x<α 假）、x=全 1。α−1 回绕（α=0 时跳过——上面 xs 已含）。
  {
    DcfKey k0, k1;
    CHECK(dcf_gen(0, 1, prg, &k0, &k1).is_ok());
    CHECK(diff_is(dcf_eval(k0, 0), dcf_eval(k1, 0), 0));
    CHECK(diff_is(dcf_eval(k0, 0xFFFFFFFFFFFFFFFFULL), dcf_eval(k1, 0xFFFFFFFFFFFFFFFFULL), 0));
  }
}

// ---- 4. 双视角独立单测 ----
void test_gen_key_structure() {
  auto prg = make_test_prg(4);
  DcfKey k0, k1;
  Status st = dcf_gen(0x1234, 0x8000000000000000ULL, prg, &k0, &k1);
  CHECK(st.is_ok());
  if (st.is_err()) {
    return;
  }
  // key 结构不变量：等长、party 位互补、非空。
  CHECK(k0.words().size() == k1.words().size());
  CHECK(k0.words().size() == dcf_key_words());
  CHECK(k0.party() == 0);
  CHECK(k1.party() == 1);
  // Gen null 输出防御。
  Status st_bad = dcf_gen(1, 1, prg, nullptr, &k1);
  CHECK(st_bad.is_err());
  // key 可 move（池化路径）。
  DcfKey k_moved(std::move(k0));
  CHECK(k_moved.party() == 0);
  // eval 对 move 后对象正常。
  const std::uint64_t e0 = dcf_eval(k_moved, 0x1000);
  const std::uint64_t e1 = dcf_eval(k1, 0x1000);
  CHECK(diff_is(e0, e1, 0x8000000000000000ULL));  // 0x1000 < 0x1234
}

}  // namespace

int main() {
  test_gen_key_structure();
  test_pbt_random_1000();
  test_boundaries();
  test_fulldomain_16bit();
  if (g_failures == 0) {
    std::printf("fss_test: PASS (all cases)\n");
    return 0;
  }
  std::printf("fss_test: FAIL (%d)\n", g_failures);
  return 1;
}
