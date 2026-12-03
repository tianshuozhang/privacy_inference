// tests/rss_test.cc —— 3PC RSS 层测试（独立 assert main）
// 覆盖：triple 拆分三方和关系、三方 Beaver mul——代数组（回归）+
// 真三方拓扑组（债务 B 任务 1：三线程 + 三对 SimChannel 成环 +
// PartyCtx 双通道，端到端对拍明文）。
//
// 真三方拓扑接线（rss.h 头注三方帧序表的落地）：
//   三对通道：ch01 = (ch01a, ch01b)（a 端归 P0），ch12（a 归 P1），
//   ch20（a 归 P2）——pair(i,j) 的 first 归 P_i、second 归 P_j。
//   P_i 的双通道（party_ctx.h 双通道扩展的 3PC 约定）：
//     channel()  = P_i → P_{i+1 mod 3}：P0 用 ch01.first、P1 用 ch12.first、
//                  P2 用 ch20.first；
//     channel2() = P_i → P_{i+2 mod 3}：P0 用 ch20.second（P0↔P2 对的
//                  P2 侧 first 之外另一端——即 (2,0) 对中归 P0 的端）、
//                  P1 用 ch01.second（(0,1) 对中归 P1 的端）、
//                  P2 用 ch12.second（(1,2) 对中归 P2 的端）。
//   SimChannel 双向：pair.first.send → pair.second.recv 且反向同。
//   验证一条：P1.channel2() = ch01.second ↔ P0.channel() = ch01.first ✓
//   （ch01 一对的两侧分别挂 P0 的右通道与 P1 的左通道）。
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#include "runtime/channel.h"
#include "runtime/party_ctx.h"
#include "runtime/thread_pool.h"
#include "crypto/prg/prg.h"
#include "share/arithmetic.h"
#include "share/rss.h"

namespace {

int g_failures = 0;
#define CHECK(cond)                                              \
  do {                                                           \
    if (!(cond)) {                                               \
      std::fprintf(stderr, "rss_test: FAIL: %s:%d: %s\n", __FILE__, \
                   __LINE__, #cond);                              \
      ++g_failures;                                              \
    }                                                            \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x52, 0x53, 0x53, 0x54, 0x45, 0x53, 0x54, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

}  // namespace

int main() {
  // ---- 1. triple 拆分三方和 ----
  {
    auto prg = make_test_prg(1);
    const std::size_t n = 4;
    std::vector<std::uint64_t> a(n), b(n), mask(3 * n);
    prg.fill(a.data(), n);
    prg.fill(b.data(), n);
    prg.fill(mask.data(), 3 * n);
    auto mats = sharea::share::make_rss_triple_material(a.data(), b.data(),
                                                        mask.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t sa = mats[0].data[i] + mats[1].data[i] + mats[2].data[i];
      const std::uint64_t sb = mats[0].data[n + i] + mats[1].data[n + i] +
                               mats[2].data[n + i];
      const std::uint64_t sc = mats[0].data[2 * n + i] + mats[1].data[2 * n + i] +
                               mats[2].data[2 * n + i];
      CHECK(sa == a[i]);
      CHECK(sb == b[i]);
      CHECK(sc == a[i] * b[i]);
    }
    std::printf("rss_test: triple split relations PASS\n");
  }

  // ---- 2. 三方 Beaver mul：代数组（回归基线）----
  {
    auto prg = make_test_prg(2);
    const std::size_t n = 4;
    // 秘密 x,y 三方拆分。
    std::vector<std::uint64_t> x(n), y(n), xm(3 * n), ym(3 * n);
    prg.fill(x.data(), n);
    prg.fill(y.data(), n);
    prg.fill(xm.data(), 3 * n);
    prg.fill(ym.data(), 3 * n);
    std::vector<std::uint64_t> x0(n), x1(n), x2(n), y0(n), y1(n), y2(n);
    for (std::size_t i = 0; i < n; ++i) {
      // 拆分：P0 = v+m0；P1 = m1−m0；P2 = −m1（和 = v）。
      const std::uint64_t m0 = xm[i], m1 = xm[n + i];
      x0[i] = x[i] + m0;
      x1[i] = m1 - m0;
      x2[i] = 0 - m1;
      const std::uint64_t n0 = ym[i], n1 = ym[n + i];
      y0[i] = y[i] + n0;
      y1[i] = n1 - n0;
      y2[i] = 0 - n1;
    }
    // triple 三方物料。
    std::vector<std::uint64_t> ta(n), tb(n), tm(3 * n);
    prg.fill(ta.data(), n);
    prg.fill(tb.data(), n);
    prg.fill(tm.data(), 3 * n);
    auto mats = sharea::share::make_rss_triple_material(ta.data(), tb.data(),
                                                        tm.data(), n);
    // 代数级回归（不经通道）：e/f 三方给定，本地合成 z 验证三方和 = x·y
    //（真三方拓扑在组 3 覆盖——本组保留 Beaver 代数回归基线）。
    {
      std::vector<std::uint64_t> e0(n), e1_(n), e2_(n), f0(n), f1_(n), f2_(n);
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环减法，有意环绕。
        e0[i] = x0[i] - mats[0].data[i];
        e1_[i] = x1[i] - mats[1].data[i];
        e2_[i] = x2[i] - mats[2].data[i];
        f0[i] = y0[i] - mats[0].data[n + i];
        f1_[i] = y1[i] - mats[1].data[n + i];
        f2_[i] = y2[i] - mats[2].data[n + i];
      }
      std::vector<std::uint64_t> e_pub(n), f_pub(n);
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环加法（三方重构），有意环绕。
        e_pub[i] = e0[i] + e1_[i] + e2_[i];
        f_pub[i] = f0[i] + f1_[i] + f2_[i];
      }
      std::vector<std::uint64_t> z_0(n), z_1(n), z_2(n);
      for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t a0_ = mats[0].data[2 * n + i];
        std::uint64_t a1_ = mats[1].data[2 * n + i];
        std::uint64_t a2_ = mats[2].data[2 * n + i];
        z_0[i] = a0_ + e_pub[i] * y0[i] + f_pub[i] * x0[i] - e_pub[i] * f_pub[i];
        z_1[i] = a1_ + e_pub[i] * y1[i] + f_pub[i] * x1[i];
        z_2[i] = a2_ + e_pub[i] * y2[i] + f_pub[i] * x2[i];
      }
      for (std::size_t i = 0; i < n; ++i) {
        CHECK(z_0[i] + z_1[i] + z_2[i] == x[i] * y[i]);
      }
      std::printf("rss_test: beaver algebra (3-party) regression PASS\n");
    }
  }

  // ---- 3. 真三方拓扑：三线程 + 三对 SimChannel 成环 + 双通道 PartyCtx ----
  // rss_beaver_mul 走 rss.h 头注三方帧序表 ①~⑥（对称 deadlock-free）——
  // 三方并行线程（交互协议多线程编排铁律：顺序单线程调用 = 死锁；
  // 三方三方同理需三线程）。
  {
    auto prg = make_test_prg(3);
    const std::size_t n = 4;
    // 秘密 x,y 三方拆分（同组 2 模式）。
    std::vector<std::uint64_t> x(n), y(n), xm(3 * n), ym(3 * n);
    prg.fill(x.data(), n);
    prg.fill(y.data(), n);
    prg.fill(xm.data(), 3 * n);
    prg.fill(ym.data(), 3 * n);
    std::vector<std::uint64_t> xs[3] = {std::vector<std::uint64_t>(n),
                                        std::vector<std::uint64_t>(n),
                                        std::vector<std::uint64_t>(n)};
    std::vector<std::uint64_t> ys[3] = {std::vector<std::uint64_t>(n),
                                        std::vector<std::uint64_t>(n),
                                        std::vector<std::uint64_t>(n)};
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环加减法（三方拆分），有意环绕。
      const std::uint64_t m0 = xm[i], m1 = xm[n + i];
      xs[0][i] = x[i] + m0;
      xs[1][i] = m1 - m0;
      xs[2][i] = 0 - m1;
      const std::uint64_t n0 = ym[i], n1 = ym[n + i];
      ys[0][i] = y[i] + n0;
      ys[1][i] = n1 - n0;
      ys[2][i] = 0 - n1;
    }
    // triple 三方物料（三方各持 (a,b,c) 段）。
    std::vector<std::uint64_t> ta(n), tb(n), tm(3 * n);
    prg.fill(ta.data(), n);
    prg.fill(tb.data(), n);
    prg.fill(tm.data(), 3 * n);
    auto mats = sharea::share::make_rss_triple_material(ta.data(), tb.data(),
                                                        tm.data(), n);

    // 三对通道成环（头注接线表）：pair(i,j) 的 first 归 P_i、second 归 P_j。
    auto ch01 = sharea::make_sim_channel_pair();  // (P0, P1)
    auto ch12 = sharea::make_sim_channel_pair();  // (P1, P2)
    auto ch20 = sharea::make_sim_channel_pair();  // (P2, P0)
    // Party 的主通道（channel() = 到右邻 P_{i+1}）：
    //   P0 主 = ch01.first；P1 主 = ch12.first；P2 主 = ch20.first。
    sharea::ThreadPool tp0(1), tp1(1), tp2(1);
    sharea::Party party0(sharea::Role::kServer, *ch01.first, tp0, 0);
    sharea::Party party1(sharea::Role::kClient, *ch12.first, tp1, 1);
    sharea::Party party2(sharea::Role::kHelper, *ch20.first, tp2, 2);
    sharea::MaterialPool m0, m1, m2;
    // 双通道 ctx（channel2() = 到左邻 P_{i+2}）：
    //   P0 左 = ch20.second（(2,0) 对归 P0 的端）；
    //   P1 左 = ch01.second（(0,1) 对归 P1 的端）；
    //   P2 左 = ch12.second（(1,2) 对归 P2 的端）。
    sharea::PartyCtx ctx0(party0, m0, 14, *ch20.second);
    sharea::PartyCtx ctx1(party1, m1, 14, *ch01.second);
    sharea::PartyCtx ctx2(party2, m2, 14, *ch12.second);
    CHECK(ctx0.has_channel2());
    CHECK(ctx1.has_channel2());
    CHECK(ctx2.has_channel2());

    std::vector<std::uint64_t> z0(n), z1(n), z2(n);
    // 三方并行（三线程——铁律：三方交互协议三线程并行编排）。
    std::thread t0([&] {
      auto s = sharea::share::rss_beaver_mul(xs[0].data(), ys[0].data(),
                                              mats[0].data.data(),
                                              mats[0].data.data() + n,
                                              mats[0].data.data() + 2 * n,
                                              true, z0.data(), n, ctx0);
      CHECK(s.is_ok());
    });
    std::thread t1([&] {
      auto s = sharea::share::rss_beaver_mul(xs[1].data(), ys[1].data(),
                                              mats[1].data.data(),
                                              mats[1].data.data() + n,
                                              mats[1].data.data() + 2 * n,
                                              false, z1.data(), n, ctx1);
      CHECK(s.is_ok());
    });
    std::thread t2([&] {
      auto s = sharea::share::rss_beaver_mul(xs[2].data(), ys[2].data(),
                                              mats[2].data.data(),
                                              mats[2].data.data() + n,
                                              mats[2].data.data() + 2 * n,
                                              false, z2.data(), n, ctx2);
      CHECK(s.is_ok());
    });
    t0.join();
    t1.join();
    t2.join();

    // 三方和 = x·y（端到端对拍明文）。
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环加法（三方 reveal），有意环绕。
      CHECK(z0[i] + z1[i] + z2[i] == x[i] * y[i]);
    }
    std::printf("rss_test: true 3-party topology (3 threads + dual-channel "
                "PartyCtx + ring of 3 SimChannel pairs) PASS\n");
  }

  // ---- 4. PBT：真三方拓扑 30 轮随机 n ----
  {
    auto prg = make_test_prg(4);
    for (int iter = 0; iter < 30; ++iter) {
      const std::size_t n = 1 + static_cast<std::size_t>(iter % 4);
      std::vector<std::uint64_t> x(n), y(n), xm(3 * n), ym(3 * n);
      prg.fill(x.data(), n);
      prg.fill(y.data(), n);
      prg.fill(xm.data(), 3 * n);
      prg.fill(ym.data(), 3 * n);
      std::vector<std::uint64_t> xs[3] = {std::vector<std::uint64_t>(n),
                                          std::vector<std::uint64_t>(n),
                                          std::vector<std::uint64_t>(n)};
      std::vector<std::uint64_t> ys[3] = {std::vector<std::uint64_t>(n),
                                          std::vector<std::uint64_t>(n),
                                          std::vector<std::uint64_t>(n)};
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环加减法（三方拆分），有意环绕。
        const std::uint64_t m0 = xm[i], m1 = xm[n + i];
        xs[0][i] = x[i] + m0;
        xs[1][i] = m1 - m0;
        xs[2][i] = 0 - m1;
        const std::uint64_t n0 = ym[i], n1 = ym[n + i];
        ys[0][i] = y[i] + n0;
        ys[1][i] = n1 - n0;
        ys[2][i] = 0 - n1;
      }
      std::vector<std::uint64_t> ta(n), tb(n), tm(3 * n);
      prg.fill(ta.data(), n);
      prg.fill(tb.data(), n);
      prg.fill(tm.data(), 3 * n);
      auto mats = sharea::share::make_rss_triple_material(ta.data(), tb.data(),
                                                          tm.data(), n);
      auto ch01 = sharea::make_sim_channel_pair();
      auto ch12 = sharea::make_sim_channel_pair();
      auto ch20 = sharea::make_sim_channel_pair();
      sharea::ThreadPool tp0(1), tp1(1), tp2(1);
      sharea::Party party0(sharea::Role::kServer, *ch01.first, tp0, 0);
      sharea::Party party1(sharea::Role::kClient, *ch12.first, tp1, 1);
      sharea::Party party2(sharea::Role::kHelper, *ch20.first, tp2, 2);
      sharea::MaterialPool m0, m1, m2;
      sharea::PartyCtx ctx0(party0, m0, 14, *ch20.second);
      sharea::PartyCtx ctx1(party1, m1, 14, *ch01.second);
      sharea::PartyCtx ctx2(party2, m2, 14, *ch12.second);
      std::vector<std::uint64_t> z0(n), z1(n), z2(n);
      std::thread t0([&] {
        auto s = sharea::share::rss_beaver_mul(xs[0].data(), ys[0].data(),
                                                mats[0].data.data(),
                                                mats[0].data.data() + n,
                                                mats[0].data.data() + 2 * n,
                                                true, z0.data(), n, ctx0);
        CHECK(s.is_ok());
      });
      std::thread t1([&] {
        auto s = sharea::share::rss_beaver_mul(xs[1].data(), ys[1].data(),
                                                mats[1].data.data(),
                                                mats[1].data.data() + n,
                                                mats[1].data.data() + 2 * n,
                                                false, z1.data(), n, ctx1);
        CHECK(s.is_ok());
      });
      std::thread t2([&] {
        auto s = sharea::share::rss_beaver_mul(xs[2].data(), ys[2].data(),
                                                mats[2].data.data(),
                                                mats[2].data.data() + n,
                                                mats[2].data.data() + 2 * n,
                                                false, z2.data(), n, ctx2);
        CHECK(s.is_ok());
      });
      t0.join();
      t1.join();
      t2.join();
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环加法（三方 reveal），有意环绕。
        CHECK(z0[i] + z1[i] + z2[i] == x[i] * y[i]);
      }
    }
    std::printf("rss_test: true 3-party topology PBT(30) PASS\n");
  }

  if (g_failures == 0) {
    std::printf("rss_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("rss_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
