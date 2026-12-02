// tests/fss_verify_test.cc —— M4-6.5-5 DCF cut-and-choose 验证测试
// （development-plan.md §7.2 fss 行/§7.4 安全语义）
//
// 覆盖：
// 1. 诚实 key 对（k 对全由 dcf_gen 生成）：verify 通过；
// 2. 恶意注入（篡改一对 key 的 words）：verify 检出 kVerificationFailed
//    （abort-with-detection；检出率 ≥1−2^-k 语义——篡改对必被功能抽查
//    命中的口径：篡改 key 的 eval 关系式破坏 → 命中即检出）；
// 3. k 边界（k=0/k>len 拒绝）。
#include <cstdio>
#include <cstdint>
#include <vector>

#include "crypto/fss/dcf.h"
#include "crypto/fss/verify.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"

namespace {

int g_failures = 0;
#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::fprintf(stderr, "fss_verify_test: FAIL: %s:%d: %s\n",      \
                   __FILE__, __LINE__, #cond);                        \
      ++g_failures;                                                   \
    }                                                                 \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x43, 0x32, 0x43, 0x54, 0x45, 0x53, 0x54, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

}  // namespace

int main() {
  const std::size_t len = 8;   // 8 对 key
  const unsigned k = 8;        // 全抽（k=len——确定性覆盖注入对）
  const unsigned n_test = 16;

  // ---- 1. 诚实：全部通过 ----
  {
    auto prg = make_test_prg(1);
    std::vector<sharea::crypto::fss::DcfKey> k0(len), k1(len);
    std::vector<std::uint64_t> alphas(len), deltas(len);
    std::vector<std::uint64_t> words(2 * len);
    prg.fill(words.data(), 2 * len);
    for (std::size_t i = 0; i < len; ++i) {
      alphas[i] = words[i] | 1ull;  // 任意 α
      deltas[i] = words[len + i] | 1ull;
      CHECK(sharea::crypto::fss::dcf_gen(alphas[i], deltas[i], prg, &k0[i], &k1[i])
                .is_ok());
    }
    std::vector<const sharea::crypto::fss::DcfKey*> p0(len), p1(len);
    for (std::size_t i = 0; i < len; ++i) {
      p0[i] = &k0[i];
      p1[i] = &k1[i];
    }
    auto s = sharea::crypto::fss::verify_dcf_keys(p0.data(), p1.data(),
                                                  alphas.data(), deltas.data(),
                                                  len, k, n_test, prg);
    CHECK(s.is_ok());
  }

  // ---- 2. 恶意注入：篡改一对 key words → 检出 ----
  {
    auto prg = make_test_prg(2);
    std::vector<sharea::crypto::fss::DcfKey> k0(len), k1(len);
    std::vector<std::uint64_t> alphas(len), deltas(len);
    std::vector<std::uint64_t> words(2 * len);
    prg.fill(words.data(), 2 * len);
    for (std::size_t i = 0; i < len; ++i) {
      alphas[i] = words[i] | 1ull;
      deltas[i] = words[len + i] | 1ull;
      CHECK(sharea::crypto::fss::dcf_gen(alphas[i], deltas[i], prg, &k0[i], &k1[i])
                .is_ok());
    }
    // 恶意篡改：第 3 对 key0 的校正词段（破坏 eval 关系式）。
    // 恶意篡改：take words 改后重建（DcfKey 无 mutable 访问器——
    // 篡改语义经 move-out/move-in 落地）。
    {
      sharea::SecretVec w3 = k0[3].take_words();
      w3[2] ^= 0x5a5a5a5a5a5a5a5aULL;
      k0[3] = sharea::crypto::fss::DcfKey(std::move(w3));
    }
    std::vector<const sharea::crypto::fss::DcfKey*> p0(len), p1(len);
    for (std::size_t i = 0; i < len; ++i) {
      p0[i] = &k0[i];
      p1[i] = &k1[i];
    }
    auto s = sharea::crypto::fss::verify_dcf_keys(p0.data(), p1.data(),
                                                  alphas.data(), deltas.data(),
                                                  len, k, n_test, prg);
    CHECK(s.is_err());
    CHECK(s.error().code == sharea::SclErrorCode::kVerificationFailed);
    std::printf("fss_verify_test: tampered key detected (abort)\n");
  }

  // ---- 3. k 边界 ----
  {
    auto prg = make_test_prg(3);
    std::vector<sharea::crypto::fss::DcfKey> k0(len), k1(len);
    std::vector<std::uint64_t> alphas(len), deltas(len);
    std::vector<std::uint64_t> words(2 * len);
    prg.fill(words.data(), 2 * len);
    for (std::size_t i = 0; i < len; ++i) {
      alphas[i] = words[i] | 1ull;
      deltas[i] = words[len + i] | 1ull;
      CHECK(sharea::crypto::fss::dcf_gen(alphas[i], deltas[i], prg, &k0[i], &k1[i])
                .is_ok());
    }
    std::vector<const sharea::crypto::fss::DcfKey*> p0(len), p1(len);
    for (std::size_t i = 0; i < len; ++i) {
      p0[i] = &k0[i];
      p1[i] = &k1[i];
    }
    auto s0 = sharea::crypto::fss::verify_dcf_keys(p0.data(), p1.data(),
                                                   alphas.data(), deltas.data(),
                                                   len, 0, n_test, prg);
    CHECK(s0.is_err());  // k=0 拒绝
    auto sbig = sharea::crypto::fss::verify_dcf_keys(p0.data(), p1.data(),
                                                     alphas.data(), deltas.data(),
                                                     len, len + 1, n_test, prg);
    CHECK(sbig.is_err());  // k>len 拒绝
  }

  if (g_failures == 0) {
    std::printf("fss_verify_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("fss_verify_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
