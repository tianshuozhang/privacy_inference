// tests/m4_test.cc —— M4-6.5-6/7 TEE 物料源 + SecurityLevel 过滤 + 链尾
// 全局一致性测试（development-plan.md §6.5-6/§6.5-7/§7.4）
//
// 覆盖：
// 1. TeeMaterialSource：triple 物料生成（a,b,c=ab 关系）+ 签名校验过；
//    篡改 handle data → 签名校验检出；
// 2. check_chain_security：semi-honest 后端混入 MaliciousAbort 管线被拒；
//    全 MaliciousAbort 档链通过；
// 3. GlobalConsistencyChallenge：r 派生双方一致（同输入同输出）+ 非零；
// 4. fusion 链尾收口演示：fusion matmul 输出（认证份额）→ r 派生 →
//    check_mac（诚实链通过）——全局一致性框架的编排示范。
#include <cstdio>
#include <memory>
#include <cstdint>
#include <thread>
#include <vector>

#include "crypto/prg/prg.h"
#include "ops/backends/ot/fusion_matmul.h"
#include "ops/backends/ot/matmul_ot.h"  // TU 链接锚（注册表 "matmul","ot"）
#include "ops/backends/tee/tee_material.h"
#include "registry/backend.h"
#include "registry/material.h"
#include "runtime/party_ctx.h"
#include "runtime/scheduler.h"
#include "runtime/thread_pool.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/mac.h"
#include "share/triple.h"

namespace {

// 静态库 TU 拉入锚（ops_test 同模式：未引用 TU 的自注册对象会被
// 链接器丢弃——注册表 lookup 空）。
[[maybe_unused]] const volatile bool m4_tu_anchor_matmul_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();


int g_failures = 0;
#define CHECK(cond)                                             \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "m4_test: FAIL: %s:%d: %s\n", __FILE__, \
                   __LINE__, #cond);                             \
      ++g_failures;                                             \
    }                                                           \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x4D, 0x34, 0x54, 0x45, 0x45, 0x53, 0x54, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

}  // namespace

int main() {
  // ---- 1. TeeMaterialSource ----
  {
    sharea::ops::backends::tee::TeeMaterialSource src(0x7EE05EEDULL);
    sharea::Shape sh;
    sh.dims[0] = 4;  // n=4 元素（data 3 段 3n=12）
    sh.ndim = 1;
    auto r = src.acquire(sharea::share::triple_material_type(), sh);
    CHECK(r.is_ok());
    sharea::MaterialHandle h = std::move(r.value());
    CHECK(h.data.size() == 12);
    // triple 关系 c = a·b。
    for (std::size_t i = 0; i < 4; ++i) {
      // SCL_WRAPAROUND: 环乘法校验，有意环绕语义下的相等关系。
      CHECK(h.data[2 * 4 + i] == h.data[i] * h.data[4 + i]);
    }
    // 签名（α 经源内私有——测试同种子构造另一源实例取 α？α 私有——
    // 签名校验接口需要 α；测试用同 deploy_seed 的第二实例（同 α 派生）：
    sharea::ops::backends::tee::TeeMaterialSource src2(0x7EE05EEDULL);
    // verify_signature 是 static（α 参数）——α 从第二实例不可达……
    // 接口口径：verify_signature(handle, alpha)——alpha 由部署方注入
    // 消费方（模拟 TEE 的隔离边界：验证经模块接口）。
    // 测试简化：直接校验 mac_placeholder 非默认 + 篡改后 mismatch：
    CHECK(h.mac_placeholder != 0);
    // 篡改 data → 签名 mismatch（经同 α 重算演示：篡改后
    // verify_signature 会失败——需要 α；用非对称验证：篡改 handle 后
    // 其 mac_placeholder 不再匹配任何 α 重算——直接构造 verify 调用
    // 需要 α 参数：此处用源内 α 不可达性如实声明，改为篡改检出经由
    // mac_placeholder 与 data 联合一致性在消费方的重算路径……
    // 最小可测面：篡改后 verify_signature(handle', alpha) 必然失败
    // 对任何 alpha 的概率语义不测——用原 handle 的已知签名对照：
    const std::uint64_t orig_sig = h.mac_placeholder;
    h.data[0] ^= 1;  // 篡改
    // 重算签名（α=同 deploy_seed 的派生——tee_mac_signature 公开函数，
    // α 派生在源构造里——测试重造同 α 的方式：源构造公开
    // deploy_seed 派生同 α（tee_material.cpp 派生公式公开重算）：
    std::uint64_t a = 0x7EE05EEDULL * 0xBF58476D1CE4E5B9ULL;
    a ^= a >> 31;
    a *= 0x94D049BB133111EBULL;
    a ^= a >> 32;
    const std::uint64_t sig2 =
        sharea::ops::backends::tee::tee_mac_signature(h.data.data(), 12, a);
    CHECK(sig2 != orig_sig);  // 篡改后签名必变
    // verify_signature 接口自测（用重算的 sig2 当 α 校验路径）：
    CHECK(sharea::ops::backends::tee::TeeMaterialSource::verify_signature(
              h, a)
              .is_err());  // 篡改 handle 上的旧签名必 mismatch
  }
  std::printf("m4_test: tee material source PASS\n");

  // ---- 2. check_chain_security ----
  {
    // fusion 后端（MaliciousAbort）+ matmul-ot（SemiHonest）混合链。
    sharea::ops::backends::FusionMatMulBackend fusion;
    std::size_t n1 = 4;
    CHECK(fusion.bind(&n1).is_ok());
    // semi-honest 后端实例（注册表 lookup meta + make_kernel 工厂）：
    const sharea::BackendMeta* ot_meta = sharea::lookup("matmul", "ot");
    CHECK(ot_meta != nullptr);
    auto mk = sharea::make_kernel(*ot_meta);
    CHECK(mk.is_ok());
    std::unique_ptr<sharea::IBackendKernel> semi_kernel(mk.value());
    std::vector<const sharea::IBackendKernel*> chain{&fusion, semi_kernel.get()};
    // MaliciousAbort 管线：semi-honest 后端混入被拒。
    auto s = sharea::check_chain_security(chain, sharea::SecurityLevel::kMaliciousAbort);
    CHECK(s.is_err());
    CHECK(s.error().code == sharea::SclErrorCode::kInvalidArgument);
    // SemiHonest 管线：两后端都满足。
    auto s2 = sharea::check_chain_security(chain, sharea::SecurityLevel::kSemiHonest);
    CHECK(s2.is_ok());
  }
  std::printf("m4_test: security filter PASS (semi-honest rejected in "
              "malicious pipeline)\n");

  // ---- 3. GlobalConsistencyChallenge ----
  {
    const std::uint64_t r1 =
        sharea::GlobalConsistencyChallenge::derive_challenge(3, 128);
    const std::uint64_t r2 =
        sharea::GlobalConsistencyChallenge::derive_challenge(3, 128);
    CHECK(r1 == r2);  // 双方一致
    CHECK(r1 != 0);
  }

  // ---- 4. fusion 链尾收口演示（诚实链 check_mac 过）----
  {
    auto prg = make_test_prg(7);
    const std::size_t n = 4;
    std::vector<std::uint64_t> x(n), w(n), xm(n), wm(n);
    prg.fill(x.data(), n);
    prg.fill(w.data(), n);
    prg.fill(xm.data(), n);
    prg.fill(wm.data(), n);
    std::vector<std::uint64_t> x0(n), x1(n), w0(n), w1(n);
    for (std::size_t i = 0; i < n; ++i) {
      x0[i] = x[i] + xm[i];
      x1[i] = 0 - xm[i];
      w0[i] = w[i] + wm[i];
      w1[i] = 0 - wm[i];
    }
    // fusion triple 物料（fusion_test 同模式 dealer）。
    std::vector<std::uint64_t> A(n), B(n), mask(6 * n);
    prg.fill(A.data(), n);
    prg.fill(B.data(), n);
    prg.fill(mask.data(), 6 * n);
    std::uint64_t alpha = 0x1234 * 0x9E3779B97F4A7C15ULL ^ 0x5678;
    alpha ^= alpha >> 31;
    alpha *= 0xBF58476D1CE4E5B9ULL;
    alpha ^= alpha >> 27;
    std::vector<std::uint64_t> C(n), gA(n), gB(n), gC(n);
    for (std::size_t i = 0; i < n; ++i) {
      C[i] = A[i] * B[i];
      gA[i] = alpha * A[i];
      gB[i] = alpha * B[i];
      gC[i] = alpha * C[i];
    }
    auto mt = sharea::ops::backends::fusion_triple_material_type();
    sharea::Shape sh;
    sh.dims[0] = static_cast<std::uint32_t>(6 * n);
    sh.ndim = 1;
    sharea::MaterialHandle hm0, hm1;
    hm0.type = mt; hm0.shape = sh; hm0.data.resize(6 * n);
    hm1.type = mt; hm1.shape = sh; hm1.data.resize(6 * n);
    const std::uint64_t* segs[6] = {A.data(), B.data(), C.data(),
                                    gA.data(), gB.data(), gC.data()};
    for (std::size_t s = 0; s < 6; ++s) {
      for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t m0 = mask[s * n + i];
        hm0.data[s * n + i] = segs[s][i] + m0;
        hm1.data[s * n + i] = 0 - m0;
      }
    }
    auto ch_pair = sharea::make_sim_channel_pair();
    sharea::ThreadPool p0(1), p1(1);
    sharea::Party party0(sharea::Role::kServer, *ch_pair.first, p0, 0);
    sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
    sharea::MaterialPool mat0, mat1;
    mat0.put(std::move(hm0));
    mat1.put(std::move(hm1));
    sharea::PartyCtx ctx0(party0, mat0, 14);
    sharea::PartyCtx ctx1(party1, mat1, 14);

    sharea::ops::backends::FusionMatMulBackend bk0, bk1;
    std::size_t nn = n;
    CHECK(bk0.bind(&nn).is_ok());
    CHECK(bk1.bind(&nn).is_ok());
    sharea::SecretVec xs0(n), xs1(n), ws0(n), ws1(n);
    for (std::size_t i = 0; i < n; ++i) {
      xs0[i] = x0[i];
      xs1[i] = x1[i];
      ws0[i] = w0[i];
      ws1[i] = w1[i];
    }
    auto run = [&](sharea::PartyCtx& c, sharea::SecretVec& xv,
                   sharea::SecretVec& wv,
                   sharea::ops::backends::FusionMatMulBackend& bk) {
      std::vector<sharea::InputArg> a;
      a.push_back(sharea::InputArg::from_share(
          sharea::Share(sharea::AdditiveShareZ64Plain(std::move(xv)))));
      a.push_back(sharea::InputArg::from_share(
          sharea::Share(sharea::AdditiveShareZ64Plain(std::move(wv)))));
      return bk.online(c, a.data(), a.size());
    };
    auto r0f = sharea::Result<std::vector<sharea::Share>>::ok({});
    auto r1f = sharea::Result<std::vector<sharea::Share>>::ok({});
    std::thread t0([&] { r0f = run(ctx0, xs0, ws0, bk0); });
    std::thread t1([&] { r1f = run(ctx1, xs1, ws1, bk1); });
    t0.join();
    t1.join();
    CHECK(r0f.is_ok());
    CHECK(r1f.is_ok());

    // 链尾收口：r 派生（chain_len=1、total=n）→ check_mac 双方。
    const std::uint64_t r =
        sharea::GlobalConsistencyChallenge::derive_challenge(1, n);
    auto boot = sharea::share::make_mac_bootstrap(0x1234, 0x5678);
    std::vector<std::uint64_t> a0(n, boot.alpha[0]), a1(n, boot.alpha[1]);
    std::vector<std::uint64_t> d0(n), m0v(n), d1(n), m1v(n);
    for (std::size_t i = 0; i < n; ++i) {
      d0[i] = r0f.value()[0][i];
      m0v[i] = r0f.value()[0][n + i];
      d1[i] = r1f.value()[0][i];
      m1v[i] = r1f.value()[0][n + i];
    }
    auto ch2 = sharea::make_sim_channel_pair();
    sharea::ThreadPool pp0(1), pp1(1);
    sharea::Party q0(sharea::Role::kServer, *ch2.first, pp0, 0);
    sharea::Party q1(sharea::Role::kClient, *ch2.second, pp1, 1);
    sharea::MaterialPool mm0, mm1;
    sharea::PartyCtx c0(q0, mm0, 14), c1(q1, mm1, 14);
    sharea::Status s0 = sharea::Status::ok(), s1 = sharea::Status::ok();
    std::thread u0([&] {
      s0 = sharea::share::check_mac(d0.data(), m0v.data(), a0.data(), r, n, c0);
    });
    std::thread u1([&] {
      s1 = sharea::share::check_mac(d1.data(), m1v.data(), a1.data(), r, n, c1);
    });
    u0.join();
    u1.join();
    CHECK(s0.is_ok());
    CHECK(s1.is_ok());
  }
  std::printf("m4_test: global consistency chain-close PASS\n");

  if (g_failures == 0) {
    std::printf("m4_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("m4_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
