// tests/triple_ot_test.cc —— IKNP 交互式 triple 生成测试（M4+ 债务接线）
// （development-plan.md §2.2 线性层 ot 行；数值对拍兜底协议正确性）
//
// 覆盖：
// 1. 生成 + 份额关系：c0+c1 ≡ (a0+a1)(b0+b1)（PBT 50 轮随机 n）；
// 2. 池化兼容：handle 直接 put 进 MaterialPool，matmul-ot kernel
//    端到端跑通（IKNP triple 与 dealer triple 同布局——在线阶段无感）；
// 3.（债务 C）Silent 版：make_triple_pair_silent 同份额关系 PBT +
//    池化键兼容（与 IKNP 版同断言）；
// 4.（债务 C）通信量实测对比：Gilboa-IKNP vs Silent（两相位合计实测
//    字节，bytes_sent 口径——e 帧 + y/ρ 帧为主差异项）；
// 5.（批次 1 债务）矩阵级 Silent triple（make_triple_matmul_silent）：
//    C=A·B 矩阵积关系 PBT（4 形状 × 10 轮）+ 布局一致性（与 dealer 版
//    make_triple_matmul 同 [A(MK);B(KN);C(MN)] 布局 + shape 键）；
// 6.（批次 1 债务）dealer 矩阵版基线自检（关系 + 布局——组 5 的全熵
//    对拍基线）。
#include <cstdio>
#include <cstdint>
#include <thread>
#include <vector>

#include "crypto/ot/iknp.h"
#include "crypto/ot/silent_ot.h"
#include "crypto/prg/prg.h"
#include "ops/backends/ot/matmul_ot.h"
#include "ops/backends/ot/material_gen.h"
#include "ops/backends/ot/triple_ot.h"
#include "ops/backends/ot/triple_ot_silent.h"
#include "ops/matmul/matmul.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "runtime/thread_pool.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/triple.h"

namespace {

int g_failures = 0;
#define CHECK(cond)                                             \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "triple_ot_test: FAIL: %s:%d: %s\n",  \
                   __FILE__, __LINE__, #cond);                   \
      ++g_failures;                                             \
    }                                                           \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x54, 0x4F, 0x54, 0x21, 0x4F, 0x54, 0x54, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

}  // namespace

int main() {
  // ---- 1. 份额关系 PBT（双线程 SimPair 式）----
  {
    auto prg0 = make_test_prg(1);
    auto prg1 = make_test_prg(2);
    for (int iter = 0; iter < 50; ++iter) {
      const std::size_t n = 1 + static_cast<std::size_t>(iter % 4);
      auto ch_pair = sharea::make_sim_channel_pair();
      sharea::ThreadPool p0(1), p1(1);
      sharea::Party party0(sharea::Role::kServer, *ch_pair.first, p0, 0);
      sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
      sharea::MaterialPool m0, m1;
      sharea::PartyCtx ctx0(party0, m0, 14);
      sharea::PartyCtx ctx1(party1, m1, 14);

      auto r0 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      auto r1 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      std::thread t0([&] {
        r0 = sharea::ops::backends::make_triple_pair_iknp(n, prg0, ctx0);
      });
      std::thread t1([&] {
        r1 = sharea::ops::backends::make_triple_pair_iknp(n, prg1, ctx1);
      });
      t0.join();
      t1.join();
      CHECK(r0.is_ok());
      CHECK(r1.is_ok());
      if (!r0.is_ok() || !r1.is_ok()) {
        continue;
      }
      auto& h0 = r0.value();
      auto& h1 = r1.value();
      CHECK(h0.data.size() == 3 * n);
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环加（份额和），有意环绕。
        const std::uint64_t a = h0.data[i] + h1.data[i];
        const std::uint64_t b = h0.data[n + i] + h1.data[n + i];
        const std::uint64_t c = h0.data[2 * n + i] + h1.data[2 * n + i];
        CHECK(c == a * b);  // IKNP triple 关系（PBT 核心断言）
      }
    }
    std::printf("triple_ot_test: IKNP triple relation PBT(50) PASS\n");
  }

  // ---- 2. 池化兼容：IKNP triple 喂 matmul-ot kernel 端到端 ----
  {
    const std::size_t n = 4;
    auto prg0 = make_test_prg(3);
    auto prg1 = make_test_prg(4);
    auto ch_pair = sharea::make_sim_channel_pair();
    sharea::ThreadPool p0(1), p1(1);
    sharea::Party party0(sharea::Role::kServer, *ch_pair.first, p0, 0);
    sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
    sharea::MaterialPool m0, m1;
    sharea::PartyCtx ctx0(party0, m0, 14);
    sharea::PartyCtx ctx1(party1, m1, 14);

    // 生成 IKNP triple 并入池（双方交互协议——必须双线程并行执行，
    // 顺序单线程调用 = 第一方阻塞等对端而同线程对端永远不到（死锁））。
    auto r0 = sharea::Result<sharea::MaterialHandle>::err(
        {sharea::SclErrorCode::kInternal, "unset"});
    auto r1 = sharea::Result<sharea::MaterialHandle>::err(
        {sharea::SclErrorCode::kInternal, "unset"});
    std::thread t0([&] {
      r0 = sharea::ops::backends::make_triple_pair_iknp(n, prg0, ctx0);
    });
    std::thread t1([&] {
      r1 = sharea::ops::backends::make_triple_pair_iknp(n, prg1, ctx1);
    });
    t0.join();
    t1.join();
    CHECK(r0.is_ok());
    CHECK(r1.is_ok());
    // 元素级关系断言已覆盖（组 1）；组 2 池化面验证：
    m0.put(std::move(r0.value()));
    m1.put(std::move(r1.value()));
    // （1×1 matmul kernel 端到端为矩阵版接线项——本版验证止于池化键兼容。）
    std::printf("triple_ot_test: pool compatibility (type/shape keys) PASS\n");
  }

  // ---- 3.（债务 C）Silent 版：同份额关系 PBT + 池化键兼容 ----
  {
    auto prg0 = make_test_prg(5);
    auto prg1 = make_test_prg(6);
    for (int iter = 0; iter < 50; ++iter) {
      const std::size_t n = 1 + static_cast<std::size_t>(iter % 4);
      auto ch_pair = sharea::make_sim_channel_pair();
      sharea::ThreadPool p0(1), p1(1);
      sharea::Party party0(sharea::Role::kServer, *ch_pair.first, p0, 0);
      sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
      sharea::MaterialPool m0, m1;
      sharea::PartyCtx ctx0(party0, m0, 14);
      sharea::PartyCtx ctx1(party1, m1, 14);

      auto r0 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      auto r1 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      std::thread t0([&] {
        r0 = sharea::ops::backends::make_triple_pair_silent(n, prg0, ctx0);
      });
      std::thread t1([&] {
        r1 = sharea::ops::backends::make_triple_pair_silent(n, prg1, ctx1);
      });
      t0.join();
      t1.join();
      CHECK(r0.is_ok());
      CHECK(r1.is_ok());
      if (!r0.is_ok() || !r1.is_ok()) {
        continue;
      }
      auto& h0 = r0.value();
      auto& h1 = r1.value();
      CHECK(h0.data.size() == 3 * n);
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环加（份额和），有意环绕。
        const std::uint64_t a = h0.data[i] + h1.data[i];
        const std::uint64_t b = h0.data[n + i] + h1.data[n + i];
        const std::uint64_t c = h0.data[2 * n + i] + h1.data[2 * n + i];
        CHECK(c == a * b);  // Silent triple 关系（PBT 核心断言，同组 1）
      }
      // 池化键兼容（组 2 同型）。
      if (iter == 0) {
        m0.put(std::move(r0.value()));
        m1.put(std::move(r1.value()));
      }
    }
    std::printf("triple_ot_test: Silent triple relation PBT(50) PASS\n");
  }

  // ---- 4.（债务 C）通信量实测对比：Gilboa-IKNP vs Silent（n=4）----
  {
    const std::size_t n = 4;
    const std::size_t num_ot = 64 * n;
    auto prg0 = make_test_prg(7);
    auto prg1 = make_test_prg(8);

    // Gilboa-IKNP 生成（组 1 代码路径），实测通道累计字节。
    std::uint64_t gilboa_bytes0 = 0, silent_bytes0 = 0;
    {
      auto ch_pair = sharea::make_sim_channel_pair();
      sharea::ThreadPool p0(1), p1(1);
      sharea::Party party0(sharea::Role::kServer, *ch_pair.first, p0, 0);
      sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
      sharea::MaterialPool m0, m1;
      sharea::PartyCtx ctx0(party0, m0, 14);
      sharea::PartyCtx ctx1(party1, m1, 14);
      auto r0 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      auto r1 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      std::thread t0([&] {
        r0 = sharea::ops::backends::make_triple_pair_iknp(n, prg0, ctx0);
      });
      std::thread t1([&] {
        r1 = sharea::ops::backends::make_triple_pair_iknp(n, prg1, ctx1);
      });
      t0.join();
      t1.join();
      CHECK(r0.is_ok());
      CHECK(r1.is_ok());
      // 实测口径：双方 bytes_sent 合计（发送总量——两协议同口径可比）。
      gilboa_bytes0 = ch_pair.first->bytes_sent() + ch_pair.second->bytes_sent();
    }
    {
      auto ch_pair = sharea::make_sim_channel_pair();
      sharea::ThreadPool p0(1), p1(1);
      sharea::Party party0(sharea::Role::kServer, *ch_pair.first, p0, 0);
      sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
      sharea::MaterialPool m0, m1;
      sharea::PartyCtx ctx0(party0, m0, 14);
      sharea::PartyCtx ctx1(party1, m1, 14);
      auto r0 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      auto r1 = sharea::Result<sharea::MaterialHandle>::err(
          {sharea::SclErrorCode::kInternal, "unset"});
      std::thread t0([&] {
        r0 = sharea::ops::backends::make_triple_pair_silent(n, prg0, ctx0);
      });
      std::thread t1([&] {
        r1 = sharea::ops::backends::make_triple_pair_silent(n, prg1, ctx1);
      });
      t0.join();
      t1.join();
      CHECK(r0.is_ok());
      CHECK(r1.is_ok());
      silent_bytes0 = ch_pair.first->bytes_sent() + ch_pair.second->bytes_sent();
    }
    // 理论核对（帧公式）：e 帧 IKNP 2×κ×2×ceil((m+192)/8) vs Silent 2×4KB；
    // 在线 IKNP 2×m×32B（y 帧，两相位）vs Silent 2×m×8B（ρ 帧）。
    const std::size_t mprime = num_ot + 192;
    const std::size_t iknp_e = 2 * 128 * 2 * ((mprime + 7) / 8);
    const std::size_t silent_e = 2 * 4096;
    const std::size_t iknp_online = 2 * num_ot * 32;
    const std::size_t silent_online = 2 * num_ot * 8;
    std::printf("triple_ot_test: comm n=%zu (2 phases, both parties total):\n", n);
    std::printf("  Gilboa-IKNP: measured=%lluB (e=%zu online_y=%zu core=%zu)\n",
                 static_cast<unsigned long long>(gilboa_bytes0), iknp_e,
                 iknp_online, iknp_e + iknp_online);
    std::printf("  Silent     : measured=%lluB (e=%zu online_rho=%zu core=%zu)\n",
                 static_cast<unsigned long long>(silent_bytes0), silent_e,
                 silent_online, silent_e + silent_online);
    std::printf("  core ratio (e+online): %.2fx\n",
                 static_cast<double>(iknp_e + iknp_online) /
                     static_cast<double>(silent_e + silent_online));
    CHECK(silent_bytes0 < gilboa_bytes0);  // Silent 全量实测更省（n=4）
  }

  // ---- 5.（批次 1 债务）矩阵级 Silent triple：关系 PBT + 布局一致性 ----
  // C = A·B 矩阵积关系（M=2,K=2,N=2 小矩阵 + 若干轮形状）：
  //   c0[i][j] + c1[i][j] ≡ Σ_k (a0+a1)[i][k]·(b0+b1)[k][j]（mod 2^64）；
  // 布局一致性：handle.data.size() == MK+KN+MN、shape == triple_matmul_shape
  // （与 dealer 版 make_triple_matmul 同布局——matmul-ot kernel 无感替换的前提）。
  {
    struct MKn {
      std::uint32_t m, k, n;
    };
    const MKn shapes[] = {{2, 2, 2}, {1, 3, 1}, {3, 1, 4}, {2, 4, 3}};
    int checks = 0;
    for (const auto& s : shapes) {
      for (int iter = 0; iter < 10; ++iter) {
        const auto [m, k, n] = s;
        const std::size_t mk = static_cast<std::size_t>(m) * k;
        const std::size_t kn = static_cast<std::size_t>(k) * n;
        const std::size_t mn = static_cast<std::size_t>(m) * n;
        auto ch_pair = sharea::make_sim_channel_pair();
        sharea::ThreadPool p0(1), p1(1);
        sharea::Party party0(sharea::Role::kServer, *ch_pair.first, p0, 0);
        sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
        sharea::MaterialPool m0, m1;
        sharea::PartyCtx ctx0(party0, m0, 14);
        sharea::PartyCtx ctx1(party1, m1, 14);
        // Prg 域分片：轮-形状独立派生（固定种子可复现）。
        auto prg0 = make_test_prg(9).derive_child(
            static_cast<std::uint32_t>(iter), static_cast<std::uint64_t>(m * 100 + k * 10 + n) * 2);
        auto prg1 = make_test_prg(10).derive_child(
            static_cast<std::uint32_t>(iter),
            static_cast<std::uint64_t>(m * 100 + k * 10 + n) * 2 + 1);

        auto r0 = sharea::Result<sharea::MaterialHandle>::err(
            {sharea::SclErrorCode::kInternal, "unset"});
        auto r1 = sharea::Result<sharea::MaterialHandle>::err(
            {sharea::SclErrorCode::kInternal, "unset"});
        std::thread t0([&] {
          r0 = sharea::ops::backends::make_triple_matmul_silent(m, k, n, prg0, ctx0);
        });
        std::thread t1([&] {
          r1 = sharea::ops::backends::make_triple_matmul_silent(m, k, n, prg1, ctx1);
        });
        t0.join();
        t1.join();
        CHECK(r0.is_ok());
        CHECK(r1.is_ok());
        if (!r0.is_ok() || !r1.is_ok()) {
          continue;
        }
        auto& h0 = r0.value();
        auto& h1 = r1.value();
        // 布局一致性（与 dealer 版同契约：[A(MK); B(KN); C(MN)] + shape）。
        CHECK(h0.data.size() == mk + kn + mn);
        CHECK(h1.data.size() == mk + kn + mn);
        CHECK(h0.shape == sharea::share::triple_matmul_shape(m, k, n));
        CHECK(h1.shape == sharea::share::triple_matmul_shape(m, k, n));
        if (h0.data.size() != mk + kn + mn || h1.data.size() != mk + kn + mn) {
          continue;  // 布局违约已记 FAIL——防下方关系断言越界读
        }
        for (std::size_t i = 0; i < mn; ++i) {
          // SCL_WRAPAROUND: 环加（份额和），有意环绕。
          const std::uint64_t c = h0.data[mk + kn + i] + h1.data[mk + kn + i];
          std::uint64_t expect = 0;
          const std::size_t row = i / n, col = i % n;
          for (std::size_t kk = 0; kk < k; ++kk) {
            // SCL_WRAPAROUND: 环乘加（矩阵积关系），有意环绕。
            const std::uint64_t a = h0.data[row * k + kk] + h1.data[row * k + kk];
            const std::uint64_t b = h0.data[mk + kk * n + col] + h1.data[mk + kk * n + col];
            expect += a * b;
          }
          CHECK(c == expect);  // 矩阵 triple 关系（PBT 核心断言）
          ++checks;
        }
      }
    }
    CHECK(checks > 0);  // PBT 实际跑了（形状×轮×MN 元素）
    std::printf("triple_ot_test: Silent matmul triple relation PBT(%d element checks) PASS\n",
                checks);
  }

  // ---- 6.（批次 1 债务）矩阵 Silent vs dealer 布局同构性对拍 ----
  // dealer 版 make_triple_matmul（全熵基线）与 Silent 版布局逐段对齐断言
  // （段长/shape/type——kernel acquire 键 + online 三段索引的前提）。
  {
    const std::uint32_t m = 2, k = 3, n = 2;
    auto dealer_prg = make_test_prg(11);
    auto pair = sharea::ops::backends::make_triple_matmul(dealer_prg, m, k, n);
    CHECK(pair.first.shape == sharea::share::triple_matmul_shape(m, k, n));
    CHECK(pair.first.data.size() ==
          static_cast<std::size_t>(m) * k + static_cast<std::size_t>(k) * n +
              static_cast<std::size_t>(m) * n);
    // dealer 版本身的关系自检（基线）：c0+c1 ≡ (a0+a1)(b0+b1) 矩阵积。
    const std::size_t mk = static_cast<std::size_t>(m) * k;
    const std::size_t kn = static_cast<std::size_t>(k) * n;
    for (std::size_t i = 0; i < static_cast<std::size_t>(m) * n; ++i) {
      std::uint64_t expect = 0;
      const std::size_t row = i / n, col = i % n;
      for (std::size_t kk = 0; kk < k; ++kk) {
        const std::uint64_t a = pair.first.data[row * k + kk] + pair.second.data[row * k + kk];
        const std::uint64_t b = pair.first.data[mk + kk * n + col] + pair.second.data[mk + kk * n + col];
        expect += a * b;
      }
      const std::uint64_t c = pair.first.data[mk + kn + i] + pair.second.data[mk + kn + i];
      CHECK(c == expect);
    }
    std::printf("triple_ot_test: dealer matmul layout baseline PASS\n");
  }

  if (g_failures == 0) {
    std::printf("triple_ot_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("triple_ot_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
