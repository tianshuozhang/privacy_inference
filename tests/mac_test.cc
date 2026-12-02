// tests/mac_test.cc —— M4-6.5-1 SPDZ MAC 认证层测试（独立 assert main）
// （development-plan.md §7.2/§7.4；coding-standard.md §8 双视角）
//
// 覆盖：
// 1. bootstrap：α 份额和 = α（PBT： dealer 重算校验）；
// 2. split_secret_mac：份额和 = x、MAC 份额和 = α·x（PBT 100 轮）；
// 3. check_mac 诚实通过（SimPair 双线程跑开口校验，100 轮随机挑战 r）；
// 4. 恶意注入：数据份额篡改（P0 改 <x>_0）→ check_mac 检出
//    kVerificationFailed（abort-with-detection，1−2^-64 概率语义实测逼近 1）；
//    MAC 份额篡改同检出；
// 5. mac_add/mac_scale_public 线性关系保持（(a+b) 的 MAC = 和的 MAC）。
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#include "runtime/channel.h"
#include "runtime/party_ctx.h"
#include "runtime/thread_pool.h"
#include "share/arithmetic.h"
#include "share/auth.h"
#include "share/mac.h"
#include "crypto/prg/prg.h"

namespace {

int g_failures = 0;
#define CHECK(cond)                                              \
  do {                                                           \
    if (!(cond)) {                                               \
      std::fprintf(stderr, "mac_test: FAIL: %s:%d: %s\n", __FILE__, \
                   __LINE__, #cond);                              \
      ++g_failures;                                              \
    }                                                            \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x4D, 0x41, 0x43, 0x54, 0x45, 0x53, 0x54, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// SimPair 最小化（tests/sim/sim.h 的独立副本要点——本测试自包含，避免
// 与 sim.h 的 dealer 物料面耦合）。
struct MacSim {
  sharea::ThreadPool pool0{1}, pool1{1};
  auto channels() {
    return sharea::make_sim_channel_pair();
  }
};

// 诚实路径 + 篡改路径共用的两方 check_mac 执行器。
// tamper: 0=诚实；1=P0 篡数据份额；2=P0 篡 MAC 份额。
bool run_check(const std::vector<std::uint64_t>& x,
               const std::vector<std::uint64_t>& alpha,
               const std::vector<std::uint64_t>& r_v,
               int tamper, bool* detected) {
  const std::size_t n = x.size();
  auto prg = make_test_prg(1);
  std::vector<std::uint64_t> words(2 * n);
  prg.fill(words.data(), 2 * n);
  std::vector<std::uint64_t> dmask(n), mmask(n);
  for (std::size_t i = 0; i < n; ++i) {
    dmask[i] = words[i];
    mmask[i] = words[n + i];
  }
  auto pr = sharea::share::split_secret_mac(x.data(), alpha.data(),
                                             dmask.data(), mmask.data(), n);
  // 拆分布局：data 段 [0,n)、MAC 段 [n,2n)。
  std::vector<std::uint64_t> x0(n), m0(n), x1(n), m1(n);
  for (std::size_t i = 0; i < n; ++i) {
    x0[i] = pr.first.data()[i];
    m0[i] = pr.first.data()[n + i];
    x1[i] = pr.second.data()[i];
    m1[i] = pr.second.data()[n + i];
  }
  if (tamper == 1) {
    x0[0] ^= 0xdeadbeefULL;  // 恶意数据份额
  } else if (tamper == 2) {
    m0[0] ^= 0xcafebabeULL;  // 恶意 MAC 份额
  }

  // α 份额拆分：与 split 同一 α（份额化 mask 从 r_v 派生——单一 α 全链一致）。
  std::vector<std::uint64_t> a0(n), a1(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加减（α 份额拆分），有意环绕。
    const std::uint64_t amask = r_v[0] ^ (i * 0x9E3779B97F4A7C15ULL);
    a0[i] = alpha[i] + amask;
    a1[i] = 0 - amask;
  }

  auto ch_pair = sharea::make_sim_channel_pair();
  sharea::ThreadPool p0(1), p1(1);
  sharea::Party party0(sharea::Role::kServer, *ch_pair.first, p0, 0);
  sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
  sharea::MaterialPool mat0, mat1;
  sharea::PartyCtx ctx0(party0, mat0, 14);
  sharea::PartyCtx ctx1(party1, mat1, 14);

  // 挑战 r 固定公开。
  const std::uint64_t r = r_v[0];
  sharea::Status s0 = sharea::Status::ok(), s1 = sharea::Status::ok();
  auto t0 = std::thread([&] {
    s0 = sharea::share::check_mac(x0.data(), m0.data(), a0.data(), r, n, ctx0);
  });
  auto t1 = std::thread([&] {
    s1 = sharea::share::check_mac(x1.data(), m1.data(), a1.data(), r, n, ctx1);
  });
  t0.join();
  t1.join();

  const bool both_ok = s0.is_ok() && s1.is_ok();
  if (tamper == 0) {
    *detected = false;
    return both_ok;  // 诚实必须全过
  }
  // 篡改：检出 = 至少一方 VerificationFailed（双方结论应一致）。
  const bool det = (s0.is_err() &&
                    s0.error().code == sharea::SclErrorCode::kVerificationFailed) ||
                   (s1.is_err() &&
                    s1.error().code == sharea::SclErrorCode::kVerificationFailed);
  *detected = det;
  return true;  // 执行本身完成（检出与否由 detected 报告）
}

}  // namespace

int main() {
  // ---- 1. bootstrap α 份额和 = α ----
  {
    auto boot = sharea::share::make_mac_bootstrap(11, 22);
    // dealer 重算 α（同公式）验证份额和。
    std::uint64_t alpha = 11 * 0x9E3779B97F4A7C15ULL ^ 22;
    alpha ^= alpha >> 31;
    alpha *= 0xBF58476D1CE4E5B9ULL;
    alpha ^= alpha >> 27;
    CHECK(boot.alpha[0] + boot.alpha[1] == alpha);
  }

  // ---- 2. split + 诚实 check（PBT 100 轮）----
  {
    auto prg = make_test_prg(2);
    std::vector<std::uint64_t> x(4), alpha(4), rv(1);
    for (int iter = 0; iter < 100; ++iter) {
      prg.fill(x.data(), 4);
      prg.fill(alpha.data(), 4);
      prg.fill(rv.data(), 1);
      // 拆分关系：份额和 = x；MAC 份额和 = α·x。
      std::vector<std::uint64_t> dmask(4), mmask(4);
      prg.fill(dmask.data(), 4);
      prg.fill(mmask.data(), 4);
      auto pr = sharea::share::split_secret_mac(x.data(), alpha.data(),
                                                 dmask.data(), mmask.data(), 4);
      for (std::size_t i = 0; i < 4; ++i) {
        CHECK(pr.first.data()[i] + pr.second.data()[i] == x[i]);
        CHECK(pr.first.data()[4 + i] + pr.second.data()[4 + i] ==
              alpha[i] * x[i]);
      }
      bool detected = true;
      CHECK(run_check(x, alpha, rv, 0, &detected));  // 诚实全过
      CHECK(!detected);
    }
  }

  // ---- 3. 恶意注入：数据份额篡改检出 ----
  {
    auto prg = make_test_prg(3);
    std::vector<std::uint64_t> x(4), alpha(4), rv(1);
    prg.fill(x.data(), 4);
    prg.fill(alpha.data(), 4);
    prg.fill(rv.data(), 1);
    bool detected = false;
    CHECK(run_check(x, alpha, rv, 1, &detected));
    CHECK(detected);
    std::printf("mac_test: tamper(data) detected=%d\n", (int)detected);
  }

  // ---- 4. 恶意注入：MAC 份额篡改检出 ----
  {
    auto prg = make_test_prg(4);
    std::vector<std::uint64_t> x(4), alpha(4), rv(1);
    prg.fill(x.data(), 4);
    prg.fill(alpha.data(), 4);
    prg.fill(rv.data(), 1);
    bool detected = false;
    CHECK(run_check(x, alpha, rv, 2, &detected));
    CHECK(detected);
    std::printf("mac_test: tamper(mac) detected=%d\n", (int)detected);
  }

  // ---- 5. 线性代数关系保持 ----
  {
    auto prg = make_test_prg(5);
    std::vector<std::uint64_t> x(2), y(2), alpha(2), dm(2), mm(2);
    prg.fill(x.data(), 2);
    prg.fill(y.data(), 2);
    prg.fill(alpha.data(), 2);
    prg.fill(dm.data(), 2);
    prg.fill(mm.data(), 2);
    auto px = sharea::share::split_secret_mac(x.data(), alpha.data(), dm.data(), mm.data(), 2);
    auto py = sharea::share::split_secret_mac(y.data(), alpha.data(), dm.data(), mm.data(), 2);
    auto sum = sharea::share::mac_add(px.first, py.first);
    // (a+b) 数据段和 = x+y；MAC 段和 = α·x+α·y = α·(x+y)。
    for (std::size_t i = 0; i < 2; ++i) {
      CHECK(sum.data()[i] + (px.second.data()[i] + py.second.data()[i]) ==
            x[i] + y[i]);
      const std::uint64_t mac_sum = sum.data()[2 + i] +
                                    (px.second.data()[2 + i] + py.second.data()[2 + i]);
      CHECK(mac_sum == alpha[i] * (x[i] + y[i]));
    }
    // 公开数乘：c·x 的 MAC = α·c·x——**双方各对自己的份额同乘 c**
    // （份额和 = c·x；MAC 段同乘保持关系——乘公开常数双方同乘即正确）。
    auto scaled0 = sharea::share::mac_scale_public(px.first, 7, true);
    auto scaled1 = sharea::share::mac_scale_public(px.second, 7, false);
    CHECK(scaled0.data()[0] + scaled1.data()[0] == 7 * x[0]);
    CHECK(scaled0.data()[2] + scaled1.data()[2] == 7 * alpha[0] * x[0]);
  }

  if (g_failures == 0) {
    std::printf("mac_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("mac_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
