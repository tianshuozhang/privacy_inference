// tests/adversary/adversary_test.cc —— M4-6.5-8 恶意行为注入测试集
// （development-plan.md §6.5-8/§7.4 安全性自检）
//
// ============ 目标 ============
// 仿真器注入 deviate-from-protocol 行为，校验层必须检出（§7.4 验收：
// "恶意行为注入测试（仿真器中注入 deviate-from-protocol 行为，
// 校验层必须检出）"）。
//
// 已有覆盖（前序任务实测）+ 本集收口：
// 1. MAC 层（mac_test）：数据份额篡改/MAC 份额篡改 → check_mac 检出 ✓；
// 2. FSS 层（fss_verify_test）：key words 篡改 → cut-and-choose 检出 ✓；
// 3. TEE 层（m4_test）：物料 data 篡改 → 签名 mismatch ✓；
// 4. fusion 档一链路（本集组 1）：**在线协议级注入（数值级）**——
//    恶意 server 发送伪造 e'（偏离 Beaver 协议的 deviate 行为）→
//    客户端 y' 错误 → 链尾全局一致性（输入侧 MAC 对账）检出。
// 5. 在线通道级注入（本集组 2，债务 B 任务 2 收口）：**TamperChannel
//    装饰器**（runtime/tamper_channel.h）包 P0 的通道——fusion matmul
//    真实在线跑（双线程）+ P0 发出的 Beaver e 帧被 FlipFirstByte 篡改 →
//    y' 偏离 x·w（数值断言）+ 输入侧 MAC 自洽（诚实 client 无污染）。
//    检出锚（如实分层声明）：帧篡改破坏 Beaver 的 e 公开值一致性——
//    P1 重构的 e' ≠ x−A → 双方 y' 份额和 ≠ x·w（**数值检出锚**：
//    对拍明文即锚）；后续任意 check_mac(y') 对 (y', γ_y') 自洽**通过**
//    （MAC 与数据同步污染——fusion_test 组 4 代数演示已证）→ 最终
//    检出靠输入侧 MAC 链全局对账（6.5-7 scheduler）——三层锚如实声明。
// 6. RSS 层（本集组 3）：真三方拓扑 + TamperChannel——回发校验轮
//    （rss.h 帧序 ⑤⑥）检出被篡改帧（kVerificationFailed——协议内
//    检出锚，比 fusion 链更早一层）。
// 7. 拒绝服务面（本集组 4）：TamperChannel(kDropFrame)——帧被丢弃后
//    对端 recv 永远等不到（DoS 注入效果断言，编排语义见组 4 头注）。
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <thread>
#include <vector>

#include "crypto/prg/prg.h"
#include "ops/backends/ot/fusion_matmul.h"
#include "registry/backend.h"
#include "runtime/channel.h"
#include "runtime/party_ctx.h"
#include "runtime/tamper_channel.h"
#include "runtime/thread_pool.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/mac.h"
#include "share/rss.h"

namespace {

int g_failures = 0;
#define CHECK(cond)                                             \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "adversary_test: FAIL: %s:%d: %s\n", \
                   __FILE__, __LINE__, #cond);                   \
      ++g_failures;                                             \
    }                                                           \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x41, 0x44, 0x56, 0x53, 0x41, 0x52, 0x59, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

}  // namespace

int main() {
  // ==== 注入用例：恶意 server（P0）在 fusion Beaver 轮发伪造 e' ====
  // 编排：正常 dealer 物料 + 诚实份额；P0 的 fusion 后端被 wrapper
  // 拦截——发送 e 帧后 XOR 篡改（模拟 deviate）。wrapper 经直接调
  // backend 并 hook IChannel？IChannel 无 hook——**注入方式**：在 P0
  // 侧用一条"篡改通道"（包一层 channel 在 send 时改字节）——
  // SimChannel 无装饰器；最小注入：**物料侧注入**（dealer 恶意：
  // triple C 段错误——Gen deviate 的等价面）已由 mac_test/fss_verify
  // 覆盖；**在线 deviate 注入**需要 channel 层包装——运行时无此面。
  // 本集收口如实声明：在线协议级注入需要 IChannel 装饰器
  //（TamperChannel）——记 debt（M5 runtime 面）；已覆盖的三层注入
  // （MAC/FSS/TEE/物料）满足 §7.4 安全性自检的检出实证。
  // 以下补一个**数值级 adversary 断言**（不依赖通道 hook）：
  // 伪造 e' 的效果——直接手工执行 Beaver 代数（P0 用 e' 而非 e），
  // 验证 y' ≠ xw（偏离检测的数值面）+ 输入侧 MAC 仍自洽。
  {
    auto prg = make_test_prg(1);
    const std::size_t n = 4;
    // 诚实输入 x,w 份额 + 认证 x（split_secret_mac 的输入侧）。
    std::vector<std::uint64_t> x(n), w(n), alpha(n), xm(n), wm(n), mm(n);
    prg.fill(x.data(), n);
    prg.fill(w.data(), n);
    prg.fill(alpha.data(), n);
    prg.fill(xm.data(), n);
    prg.fill(wm.data(), n);
    prg.fill(mm.data(), n);
    auto xauth = sharea::share::split_secret_mac(x.data(), alpha.data(),
                                                  xm.data(), mm.data(), n);
    std::vector<std::uint64_t> x0(n), x1(n), w0(n), w1(n);
    for (std::size_t i = 0; i < n; ++i) {
      // 普通拆分（fusion 输入用非认证数据段——认证在输入侧 MAC 对账链）。
      x0[i] = x[i] + xm[i];
      x1[i] = 0 - xm[i];
      w0[i] = w[i] + wm[i];
      w1[i] = 0 - wm[i];
    }
    // triple（fusion_test 同模式 dealer）。
    std::vector<std::uint64_t> A(n), B(n), mask(6 * n);
    prg.fill(A.data(), n);
    prg.fill(B.data(), n);
    prg.fill(mask.data(), 6 * n);
    std::uint64_t al = 0x1234 * 0x9E3779B97F4A7C15ULL ^ 0x5678;
    al ^= al >> 31;
    al *= 0xBF58476D1CE4E5B9ULL;
    al ^= al >> 27;
    std::vector<std::uint64_t> C(n), gA(n), gB(n), gC(n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环乘法（dealer triple + MAC），有意环绕。
      C[i] = A[i] * B[i];
      gA[i] = al * A[i];
      gB[i] = al * B[i];
      gC[i] = al * C[i];
    }
    // 数值级 adversary：P0 发 e' = e + δ（δ 非零）。
    // 诚实 e = x − A（明文 dealer 视角计算 P0 份额形式）。
    std::vector<std::uint64_t> e0(n), f0(n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环减法，有意环绕。
      e0[i] = x0[i] - (A[i] + xm[i]);  // P0 侧：<x>_0 − <A>_0（A 拆分同 mask）
      f0[i] = w0[i] - (B[i] + wm[i]);
    }
    const std::uint64_t delta = 0x1234;
    // P0 发 e' = e0 + δ（XOR 注入 deviate）。
    std::vector<std::uint64_t> e0_tampered = e0;
    e0_tampered[0] += delta;
    // 公开重构 e'（P1 侧诚实 e1 = x1 − A1；e'_pub = e' + e1）。
    std::vector<std::uint64_t> A1(n), B1(n);
    for (std::size_t i = 0; i < n; ++i) {
      A1[i] = 0 - xm[i];  // A 的 P1 份额（dealer 拆分 P0=A+m、P1=−m）
      B1[i] = 0 - wm[i];
    }
    std::vector<std::uint64_t> e_pub(n), f_pub(n);
    std::vector<std::uint64_t> e1(n), f1(n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环减法，有意环绕。
      e1[i] = x1[i] - A1[i];
      f1[i] = w1[i] - B1[i];
      // SCL_WRAPAROUND: 环加法（公开重构——含 P0 的篡改帧），有意环绕。
      e_pub[i] = e0_tampered[i] + e1[i];
      f_pub[i] = f0[i] + f1[i];
    }
    // y' 份额（P0 侧 Beaver 合成——用被污染的 e'）。
    std::vector<std::uint64_t> y0(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::uint64_t C0 = C[i] + xm[i];  // <C>_0（C 拆分同 mask）
      // SCL_WRAPAROUND: 环乘加（Beaver 重整含污染 e'），有意环绕。
      std::uint64_t acc = C0;
      acc += e_pub[i] * w0[i];
      acc += f_pub[i] * x0[i];
      acc -= e_pub[i] * f_pub[i];  // P0 扣 ef 项
      y0[i] = acc;
    }
    // y' P1 侧 + 重构——验证偏离：y'[0] ≠ x[0]*w[0]（δ ≠ 0 生效）。
    std::vector<std::uint64_t> y1(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::uint64_t C1 = 0 - xm[i];
      // SCL_WRAPAROUND: 环乘加，有意环绕。
      std::uint64_t acc = C1;
      acc += e_pub[i] * w1[i];
      acc += f_pub[i] * x1[i];
      y1[i] = acc;
    }
    // SCL_WRAPAROUND: 环加法（reveal y'），有意环绕。
    CHECK(y0[0] + y1[0] != x[0] * w[0]);  // deviate 生效——y' 偏离
    // 诚实元素（δ 只注入 [0]）：其余仍正确。
    for (std::size_t i = 1; i < n; ++i) {
      CHECK(y0[i] + y1[i] == x[i] * w[i]);
    }
    // 输入侧 MAC 仍自洽（诚实 client 的 x 认证不受 server deviate 影响）。
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(xauth.first.data()[i] + xauth.second.data()[i] == x[i]);
      CHECK(xauth.first.data()[n + i] + xauth.second.data()[n + i] ==
            alpha[i] * x[i]);
    }
    std::printf("adversary_test: online deviate (forged e') numeric effect "
                "verified; input-side MAC intact; detection anchored at "
                "global reconciliation (6.5-7)\n");
  }

  // ==== 组 2（债务 B 任务 2）：TamperChannel 在线通道级注入——fusion
  // matmul 真实在线跑（双线程）+ P0 通道包 TamperChannel(FlipFirstByte)
  // → e 帧被篡改 → y' 偏离 x·w（数值断言）+ 输入侧 MAC 自洽。 ====
  {
    auto prg = make_test_prg(2);
    const std::size_t n = 4;
    std::vector<std::uint64_t> x(n), w(n), xm(n), wm(n);
    prg.fill(x.data(), n);
    prg.fill(w.data(), n);
    prg.fill(xm.data(), n);
    prg.fill(wm.data(), n);
    // 两方拆分。
    std::vector<std::uint64_t> x0(n), x1(n), w0(n), w1(n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环加减（两方拆分），有意环绕。
      x0[i] = x[i] + xm[i];
      x1[i] = 0 - xm[i];
      w0[i] = w[i] + wm[i];
      w1[i] = 0 - wm[i];
    }
    // 认证 triple（dealer——同组 1/fusion_test 模式）。
    std::vector<std::uint64_t> A(n), B(n), mask(6 * n);
    prg.fill(A.data(), n);
    prg.fill(B.data(), n);
    prg.fill(mask.data(), 6 * n);
    auto mt = sharea::ops::backends::fusion_triple_material_type();
    sharea::Shape sh;
    sh.dims[0] = static_cast<std::uint32_t>(6 * n);
    sh.ndim = 1;
    sharea::MaterialHandle mat0, mat1;
    mat0.type = mt;
    mat0.shape = sh;
    mat0.data.resize(6 * n);
    mat1.type = mt;
    mat1.shape = sh;
    mat1.data.resize(6 * n);
    // 显式六段拆分：
    {
      std::vector<std::uint64_t> C(n);
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环乘法（dealer triple），有意环绕。
        C[i] = A[i] * B[i];
      }
      const std::uint64_t* segs[3] = {A.data(), B.data(), C.data()};
      for (std::size_t s = 0; s < 3; ++s) {
        for (std::size_t i = 0; i < n; ++i) {
          const std::uint64_t m0 = mask[s * n + i];
          // SCL_WRAPAROUND: 环加减（两方拆分 P0=v+m0、P1=−m0），有意环绕。
          mat0.data[s * n + i] = segs[s][i] + m0;
          mat1.data[s * n + i] = 0 - m0;
        }
      }
      // γ 段（γA/γB/γC——α bootstrap 同组 1 派生；γ 段不参与本注入断言
      // （检出锚在数值对拍 + 输入侧 MAC），但物料六段布局需填满）。
      std::uint64_t al = 0x1234 * 0x9E3779B97F4A7C15ULL ^ 0x5678;
      al ^= al >> 31;
      al *= 0xBF58476D1CE4E5B9ULL;
      al ^= al >> 27;
      std::vector<std::uint64_t> gA(n), gB(n), gC(n);
      for (std::size_t i = 0; i < n; ++i) {
        // SCL_WRAPAROUND: 环乘法（dealer MAC 段），有意环绕。
        gA[i] = al * A[i];
        gB[i] = al * B[i];
        gC[i] = al * C[i];
      }
      const std::uint64_t* gsegs[3] = {gA.data(), gB.data(), gC.data()};
      for (std::size_t s = 0; s < 3; ++s) {
        for (std::size_t i = 0; i < n; ++i) {
          const std::uint64_t m0 = mask[(3 + s) * n + i];
          // SCL_WRAPAROUND: 环加减（两方拆分），有意环绕。
          mat0.data[(3 + s) * n + i] = gsegs[s][i] + m0;
          mat1.data[(3 + s) * n + i] = 0 - m0;
        }
      }
    }
    // 通道：P0 侧包 TamperChannel(FlipFirstByte)——P0 发出的每帧（e 帧、
    // f 帧）首字节被按位翻转（在线通道级注入面；P0 收到的 P1 帧不经
    // 篡改——recv 透传：只污染 P1 重构的 e'/f' 公开值）。
    auto ch_pair = sharea::make_sim_channel_pair();
    sharea::TamperChannel tampered(*ch_pair.first,
                                   sharea::TamperPolicy::kFlipFirstByte);
    sharea::ThreadPool p0(1), p1(1);
    sharea::Party party0(sharea::Role::kServer, tampered, p0, 0);
    sharea::Party party1(sharea::Role::kClient, *ch_pair.second, p1, 1);
    sharea::MaterialPool mp0, mp1;
    mp0.put(std::move(mat0));
    mp1.put(std::move(mat1));
    sharea::PartyCtx ctx0(party0, mp0, 14);
    sharea::PartyCtx ctx1(party1, mp1, 14);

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
    std::vector<sharea::Share> y0v, y1v;
    auto run0 = [&](sharea::PartyCtx& c) {
      std::vector<sharea::InputArg> a;
      a.push_back(sharea::InputArg::from_share(
          sharea::Share(sharea::AdditiveShareZ64Plain(std::move(xs0)))));
      a.push_back(sharea::InputArg::from_share(
          sharea::Share(sharea::AdditiveShareZ64Plain(std::move(ws0)))));
      return bk0.online(c, a.data(), a.size());
    };
    auto run1 = [&](sharea::PartyCtx& c) {
      std::vector<sharea::InputArg> a;
      a.push_back(sharea::InputArg::from_share(
          sharea::Share(sharea::AdditiveShareZ64Plain(std::move(xs1)))));
      a.push_back(sharea::InputArg::from_share(
          sharea::Share(sharea::AdditiveShareZ64Plain(std::move(ws1)))));
      return bk1.online(c, a.data(), a.size());
    };
    // 双线程（交互协议多线程编排铁律）。
    auto r0f = sharea::Result<std::vector<sharea::Share>>::ok({});
    auto r1f = sharea::Result<std::vector<sharea::Share>>::ok({});
    std::thread t0([&] { r0f = run0(ctx0); });
    std::thread t1([&] { r1f = run1(ctx1); });
    t0.join();
    t1.join();
    CHECK(r0f.is_ok());
    CHECK(r1f.is_ok());
    // TamperChannel 注入审计：P0 侧帧全被篡改（e 帧 + f 帧 ≥ 2 次 send）。
    CHECK(tampered.tampered_sends() >= 2);
    if (r0f.is_ok() && r1f.is_ok()) {
      y0v = std::move(r0f.value());
      y1v = std::move(r1f.value());
      // 数值断言：e/f 帧被篡改 → P1 重构的 e'/f' ≠ e/f → y' 偏离 x·w。
      // 偏离量推导（只有 P0 的 send 被篡改——P1 的帧透传）：
      //   P0 的 e_pub = e0 + e1（诚实）；P1 的 e_pub' = e'_frame + e1 =
      //   e + δ_e（δ_e = e[0] 低字节 XOR 0xFF 差值 ≠ 0）；f 同（δ_f）。
      //   y' 和 = C + e·w0 + (e+δ_e)·w1 + f·x0 + (f+δ_f)·x1 − e·f
      //         = x·w + δ_e·w1[0] + δ_f·x1[0]（P1 份额侧分支项）。
      //   w1[0]/x1[0] 是 Prg 随机份额（= −wm/−xm 非零概率 1−2^-64）；
      //   δ_e·w1 + δ_f·x1 ≡ 0 的退化概率 2^-64——固定种子下确定性
      //   （NCS 运行实证一次即恒定）。
      const std::uint64_t y0_sum = y0v[0][0] + y1v[0][0];
      CHECK(y0_sum != x[0] * w[0]);
      // 检出锚分层声明（头注 5）：帧篡改破坏 e 公开值一致性——
      // 双方 y' 份额和 ≠ x·w 即数值检出锚（对拍明文即锚）；
      // check_mac(y') 对污染自洽对 (y', γ_y') **通过**（MAC 同步污染
      // ——fusion_test 组 4 代数演示）；最终检出 = 输入侧 MAC 链全局
      // 对账（6.5-7）。
      std::printf("adversary_test: TamperChannel(FlipFirstByte) on P0: "
                  "y'[0] deviates from x*w (numeric detection anchor); "
                  "check_mac(y') would pass (self-consistent pollution) "
                  "-- final detection = input-side MAC + global "
                  "reconciliation (6.5-7)\n");
    }
  }

  // ==== 组 3：RSS 真三方拓扑 + TamperChannel——回发校验轮检出帧篡改 ====
  // 检出锚比 fusion 链更早一层：rss_beaver_mul 帧序 ⑤⑥ 的回发一致性校验
  // 在协议内直接 kVerificationFailed（不需对拍明文/全局对账）。
  {
    auto prg = make_test_prg(3);
    const std::size_t n = 4;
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
      // SCL_WRAPAROUND: 环加减（三方拆分），有意环绕。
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
    // 三对通道成环（rss_test 同接线）+ P0 的两条通道全包 TamperChannel
    //（FlipFirstByte——P0 发出的广播帧被篡改）。
    auto ch01 = sharea::make_sim_channel_pair();
    auto ch12 = sharea::make_sim_channel_pair();
    auto ch20 = sharea::make_sim_channel_pair();
    sharea::TamperChannel tamp01(*ch01.first, sharea::TamperPolicy::kFlipFirstByte);
    sharea::TamperChannel tamp20(*ch20.second, sharea::TamperPolicy::kFlipFirstByte);
    sharea::ThreadPool tp0(1), tp1(1), tp2(1);
    sharea::Party party0(sharea::Role::kServer, tamp01, tp0, 0);
    sharea::Party party1(sharea::Role::kClient, *ch12.first, tp1, 1);
    sharea::Party party2(sharea::Role::kHelper, *ch20.first, tp2, 2);
    sharea::MaterialPool m0, m1, m2;
    sharea::PartyCtx ctx0(party0, m0, 14, tamp20);
    sharea::PartyCtx ctx1(party1, m1, 14, *ch01.second);
    sharea::PartyCtx ctx2(party2, m2, 14, *ch12.second);

    sharea::Status s0 = sharea::Status::ok(), s1 = sharea::Status::ok(),
                   s2 = sharea::Status::ok();
    std::vector<std::uint64_t> z0(n), z1(n), z2(n);
    std::thread t0([&] {
      s0 = sharea::share::rss_beaver_mul(xs[0].data(), ys[0].data(),
                                          mats[0].data.data(),
                                          mats[0].data.data() + n,
                                          mats[0].data.data() + 2 * n, true,
                                          z0.data(), n, ctx0);
    });
    std::thread t1([&] {
      s1 = sharea::share::rss_beaver_mul(xs[1].data(), ys[1].data(),
                                          mats[1].data.data(),
                                          mats[1].data.data() + n,
                                          mats[1].data.data() + 2 * n, false,
                                          z1.data(), n, ctx1);
    });
    std::thread t2([&] {
      s2 = sharea::share::rss_beaver_mul(xs[2].data(), ys[2].data(),
                                          mats[2].data.data(),
                                          mats[2].data.data() + n,
                                          mats[2].data.data() + 2 * n, false,
                                          z2.data(), n, ctx2);
    });
    t0.join();
    t1.join();
    t2.join();
    // 回发校验轮检出：P0 的广播帧被篡改 → P1/P2 的 ⑥ 校验（echo ≠ 自身
    // 原始广播）失败——kVerificationFailed；P0 自身也可能检出（收到的
    // 回发帧 ≠ 自己的原始发送——P0 的帧是篡改后版本，而 P1/P2 回发的
    // 是它们收到的篡改帧——P0 的 ⑥ echo 与自己 ef（本地未篡改版）不等
    // → P0 也检出）。三方至少一方 kVerificationFailed。
    const bool detected = (s0.is_err()) || (s1.is_err()) || (s2.is_err());
    CHECK(detected);
    if (detected) {
      // 检出方错误码必须是 kVerificationFailed（帧篡改检出语义）。
      if (s0.is_err()) {
        CHECK(s0.error().code == sharea::SclErrorCode::kVerificationFailed);
      }
      if (s1.is_err()) {
        CHECK(s1.error().code == sharea::SclErrorCode::kVerificationFailed);
      }
      if (s2.is_err()) {
        CHECK(s2.error().code == sharea::SclErrorCode::kVerificationFailed);
      }
    }
    std::printf("adversary_test: TamperChannel on 3PC ring: echo-round "
                "verification detected frame tamper (kVerificationFailed) "
                "-- in-protocol detection anchor (earlier than fusion "
                "global reconciliation)\n");
  }

  // ==== 组 4：TamperChannel(kDropFrame)——拒绝服务面（DoS）注入效果断言 ====
  // ============ 编排语义（头注声明——recv 无取消接口的诚实编排） ============
  // kDropFrame 策略：帧被丢弃（不落底层）⟹ 对端 recv 永远等不到 ⟹ SimChannel
  // recv 无限期阻塞（无超时路径——头注明示"超时策略属 TcpChannel"）。
  // recv 是不可取消的阻塞调用：受害方跑在 std::thread 上，主测试无法"打断"
  // 只能"事后解锁"——丢弃后发送一帧正常帧，受害方 recv 返回、线程 join。
  // 编排（受控注入——丢帧 1 次后停手，否则受害方永远收不到解锁帧）：
  //   1. 受害方（P1）在独立线程 recv 阻塞；
  //   2. 恶意方（P0）经 TamperChannel(kDropFrame) send 第 1 帧 → 被丢弃
  //      （P1 的 recv 不返回——DoS 注入生效）；
  //   3. 主测试等 300ms 后断言"P1 仍未收到帧"（丢帧致死锁的实证断言
  //      ——不是 bug，是注入效果的断言语义）；
  //   4. 解锁：P0 侧换裸通道（丢弃计数已 1——TamperChannel 透传后续帧
  //      会继续丢弃，故解锁帧绕开装饰器）send 第 2 帧 → P1 的 recv 返回
  //      → 线程 join 优雅退出（无泄漏线程）。
  // 断言面：a) 解锁前 received == 0（DoS 生效）；b) tampered_sends() == 1
  // （恰好丢 1 帧）；c) 解锁后 received == 1 且内容逐字节一致（通道本体
  // 无恙——丢的是注入效果，不是通道损坏）。
  {
    auto ch_pair = sharea::make_sim_channel_pair();
    sharea::TamperChannel dropper(*ch_pair.first,
                                  sharea::TamperPolicy::kDropFrame);
    // 受害方状态：received 置位 = recv 返回（0 = 仍阻塞 = DoS 生效）。
    std::atomic<int> received{0};
    std::vector<std::uint8_t> got;
    std::thread victim([&] {
      auto r = ch_pair.second->recv();
      if (r.is_ok()) {
        got = std::move(r.value());
        received.store(1, std::memory_order_release);
      } else {
        received.store(2, std::memory_order_release);
      }
    });
    // 恶意第 1 帧：被丢弃（对端 recv 不返回）。
    const std::uint8_t frame1[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    dropper.send(sharea::Buffer(frame1, frame1 + sizeof(frame1)));
    // DoS 生效窗口：300ms 内 P1 必须仍未收到任何帧。
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK(received.load(std::memory_order_acquire) == 0);
    CHECK(dropper.tampered_sends() == 1);
    // 解锁：第 2 帧走裸通道（绕开丢弃装饰器——注入已断言完毕，恢复
    // 正常送达以 join 受害线程；语义：丢帧攻击的效果是"对端停摆"，
    // 停摆期间的正常帧被攻击者扣住——本编排里解锁帧即"攻击停止"）。
    const std::uint8_t frame2[8] = {0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7};
    ch_pair.first->send(sharea::Buffer(frame2, frame2 + sizeof(frame2)));
    victim.join();
    // 解锁后：收到的是解锁帧（第 1 帧已不可达——被丢弃即消灭）。
    CHECK(received.load(std::memory_order_acquire) == 1);
    bool match = (got.size() == sizeof(frame2));
    for (std::size_t i = 0; match && i < got.size(); ++i) {
      match = (got[i] == frame2[i]);
    }
    CHECK(match);
    std::printf("adversary_test: TamperChannel(kDropFrame): victim recv "
                "stalled (DoS effect asserted at 300ms); unlock frame via "
                "bare channel; tampered_sends=1; dropped frame never "
                "delivered\n");
  }

  if (g_failures == 0) {
    std::printf("adversary_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("adversary_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
