// tests/ot_silent_test.cc —— Silent OT（LS-IKNP）测试（development-plan.md
// §6.3-1、coding-standard §8 双视角/三层）
//
// 独立文件（不并入 ot_test.cc）：现有 ot_test 组零改动（追加原则），
// Silent OT 的"实验性"状态（头注局限声明）在测试布局上独立可见。
//
// 覆盖：
// 1. 双视角：sender/receiver 两侧离线 API 独立单测（帧长度契约、状态机
//    错误路径）；
// 2. chosen 模式 1000 对批量（随机 choices/msgs）：m_{c_i} 精确恢复 +
//    对侧 payload 不匹配（OT 语义双侧）；
// 3. raw correlate 模式：sender (x_0,x_1) vs receiver (r, x_r)——关联
//    一致性 + r 的语义（字节 0/1）+ pads 与对侧非选中槽不等（统计性）；
// 4. KOS 校验路径：诚实通过 + 篡改 check_frame（t_sum/r_sum 两处）检出
//    kVerificationFailed；
// 5. 与 IKNP 对拍（功能一致性）：同 choice 向量两种实现各跑，receiver
//    输出均满足 OT 语义（= 选中侧 payload；非数值一致性——payload 随机性
//    来自不同掩码流）；
// 6. 离线通信量对比打印（§2.3 验证口径）：e_frame IKNP κ×2×ceil(m'/8) vs
//    Silent 恒 4KB（stdout 打印实测数字——测试输出供 PROGRESS 抄录）。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "crypto/ot/iknp.h"
#include "crypto/ot/silent_ot.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"

using namespace sharea;
using namespace sharea::crypto::ot;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                     \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::fprintf(stderr, "ot_silent_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__,    \
                   #cond);                                                              \
      ++g_failures;                                                                     \
    }                                                                                   \
  } while (0)

// 测试 PRG（固定种子，可复现；§4.3 测试专用）。
sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x53, 0x49, 0x4c, 0x45, 0x4e, 0x54, 0x30, 0x30,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// ---- 1. 双视角：两侧 API 独立 + 状态机错误路径 ----
void test_silent_two_party_offline() {
  const std::size_t m = 64;
  const std::size_t mprime = m + kSilentCheckRows;
  std::vector<std::uint8_t> c_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kSilentEFrameBytes);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kSilentCheckFrameBytes);

  // 状态机：未初始化先调后步 → kInvalidArgument。
  SilentOtSender sender;
  SilentOtReceiver receiver;
  std::vector<std::uint8_t> dummy(kSilentEFrameBytes, 0);
  CHECK(sender.base_ot_step2(dummy.data()).is_err());
  CHECK(receiver.base_ot_step2(dummy.data(), dummy.data()).is_err());

  // receiver 帧 1（payload 方：σ/T_base/r_base + 扩张 + C）。
  CHECK(receiver.base_ot_step1(m, c_frame.data()).is_ok());
  CHECK(receiver.num_ot() == m);
  CHECK(receiver.mprime() == mprime);
  // sender 帧 2（choice 方：s + PK）。
  CHECK(sender.base_ot_step1(c_frame.data(), m, pk_frame.data()).is_ok());
  // receiver 帧 3（payload 对 → e_frame 恒定 4KB——长度契约）。
  CHECK(receiver.base_ot_step2(pk_frame.data(), e_frame.data()).is_ok());
  CHECK(e_frame.size() == kSilentKappa * 2 * kSilentSeedBytes);
  CHECK(e_frame.size() == 4096);  // §2.3 口径：恒定 4KB
  // sender 解 Q_base。
  CHECK(sender.base_ot_step2(e_frame.data()).is_ok());
  // KOS 三帧（诚实路径）。
  CHECK(sender.kos_make_chi(chi_frame.data()).is_ok());
  CHECK(receiver.kos_check(chi_frame.data(), check_frame.data()).is_ok());
  CHECK(sender.kos_verify(check_frame.data()).is_ok());
}

// ---- 2. chosen 模式 1000 对批量 ----
void test_silent_chosen_batch_1000() {
  const std::size_t m = 1000;
  std::vector<std::uint8_t> choices(m);
  std::vector<std::uint8_t> msgs0(m * kSilentMsgBytes), msgs1(m * kSilentMsgBytes),
      out(m * kSilentMsgBytes);
  auto prg = make_test_prg(11);
  std::vector<std::uint64_t> words(m / 64 + 1 + (m * 32) / 8 + 1);
  prg.fill(words.data(), words.size());
  const auto* wb = reinterpret_cast<const std::uint8_t*>(words.data());
  for (std::size_t i = 0; i < m; ++i) {
    choices[i] = static_cast<std::uint8_t>(wb[i] & 1u);
  }
  for (std::size_t i = 0; i < m * kSilentMsgBytes; ++i) {
    msgs0[i] = wb[m + i];
    msgs1[i] = wb[m + m * kSilentMsgBytes + i];
  }
  Status st = silent_ot_joint_ot(choices.data(), m, msgs0.data(), msgs1.data(), out.data());
  CHECK(st.is_ok());
  if (st.is_ok()) {
    for (std::size_t i = 0; i < m; ++i) {
      const std::uint8_t* expect = (choices[i] == 0)
                                       ? msgs0.data() + i * kSilentMsgBytes
                                       : msgs1.data() + i * kSilentMsgBytes;
      if (std::memcmp(out.data() + i * kSilentMsgBytes, expect, kSilentMsgBytes) != 0) {
        std::fprintf(stderr, "ot_silent_test: chosen mismatch at %zu (c=%u)\n", i,
                     static_cast<unsigned>(choices[i]));
        ++g_failures;
        return;
      }
    }
    // 对侧不匹配（OT 语义：receiver 不得拿到 m_{1-c_i}——捕获"两侧都给"bug）。
    bool any_oppo = false;
    for (std::size_t i = 0; i < m && !any_oppo; ++i) {
      const std::uint8_t* opposite = (choices[i] == 0)
                                         ? msgs1.data() + i * kSilentMsgBytes
                                         : msgs0.data() + i * kSilentMsgBytes;
      if (std::memcmp(out.data() + i * kSilentMsgBytes, opposite, kSilentMsgBytes) == 0) {
        any_oppo = true;
      }
    }
    CHECK(!any_oppo);
  }
}

// ---- 3. raw correlate 模式（零在线通信）----
void test_silent_raw_correlate() {
  const std::size_t m = 512;
  std::vector<std::uint8_t> x_frame(m * 2 * kSilentMsgBytes);
  std::vector<std::uint8_t> r_out(m), pads_out(m * kSilentMsgBytes);
  Status st = silent_ot_joint_correlate(m, x_frame.data(), r_out.data(), pads_out.data());
  CHECK(st.is_ok());
  if (st.is_ok()) {
    for (std::size_t i = 0; i < m; ++i) {
      // r_i ∈ {0,1}（字节语义）。
      CHECK(r_out[i] == 0 || r_out[i] == 1);
      // 关联一致性：pads_out[i] == x_frame 的 r_i 槽位（OT 语义核心）。
      const std::uint8_t* x_sel = x_frame.data() + i * 2 * kSilentMsgBytes +
                                  r_out[i] * kSilentMsgBytes;
      if (std::memcmp(pads_out.data() + i * kSilentMsgBytes, x_sel, kSilentMsgBytes) != 0) {
        std::fprintf(stderr, "ot_silent_test: correlate mismatch at %zu (r=%u)\n", i,
                     static_cast<unsigned>(r_out[i]));
        ++g_failures;
        return;
      }
      // 非选中槽 ≠ 选中槽（统计性——掩码流独立；捕获"两槽相同"bug）。
      const std::uint8_t* x_oppo = x_frame.data() + i * 2 * kSilentMsgBytes +
                                   (1 - r_out[i]) * kSilentMsgBytes;
      CHECK(std::memcmp(x_sel, x_oppo, kSilentMsgBytes) != 0);
    }
    // r 的统计面：全 0/全 1 不可信（2^{-m}——固定种子下确定性断言）。
    std::size_t ones = 0;
    for (std::size_t i = 0; i < m; ++i) {
      ones += r_out[i];
    }
    CHECK(ones > 0 && ones < m);
  }
}

// ---- 4. KOS 校验路径（篡改检出）----
void test_silent_kos_paths() {
  const std::size_t m = 96;
  const std::size_t mprime = m + kSilentCheckRows;
  std::vector<std::uint8_t> c_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kSilentEFrameBytes);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kSilentCheckFrameBytes);

  SilentOtReceiver receiver;
  SilentOtSender sender;
  CHECK(receiver.base_ot_step1(m, c_frame.data()).is_ok());
  CHECK(sender.base_ot_step1(c_frame.data(), m, pk_frame.data()).is_ok());
  CHECK(receiver.base_ot_step2(pk_frame.data(), e_frame.data()).is_ok());
  CHECK(sender.base_ot_step2(e_frame.data()).is_ok());
  CHECK(sender.kos_make_chi(chi_frame.data()).is_ok());
  CHECK(receiver.kos_check(chi_frame.data(), check_frame.data()).is_ok());

  // 4a. 诚实：通过。
  CHECK(sender.kos_verify(check_frame.data()).is_ok());

  // 4b. 篡改 t_sum 首字节：kVerificationFailed。
  std::vector<std::uint8_t> bad(check_frame);
  bad[0] = static_cast<std::uint8_t>(bad[0] ^ 0x40);
  Status st_bad = sender.kos_verify(bad.data());
  CHECK(st_bad.is_err());
  if (st_bad.is_err()) {
    CHECK(st_bad.error().code == SclErrorCode::kVerificationFailed);
  }

  // 4c. 篡改 r_sum：检出。
  std::vector<std::uint8_t> bad2(check_frame);
  bad2[kSilentMsgBytes] = static_cast<std::uint8_t>(bad2[kSilentMsgBytes] ^ 1u);
  CHECK(sender.kos_verify(bad2.data()).is_err());

  // 4d. 篡改 e_frame（receiver 侧行不一致注入：某列 payload 翻转 1 bit——
  // 模拟 r_base 跨列不一致/恶意列）：sender 解 Q_base 后 KOS 校验按概率
  // 检出（w_j=1 时该列进 t_sum 约束——单次 χ 检出概率 ≈ 1/2；重复试验
  // 直到检出，32 次上限（总漏检概率 ≤ 2^{-32}，概率语义断言——与 IKNP
  // KOS 的检出强度同型，silent_ot.h 局限声明第 2 条））。
  bool detected = false;
  for (int trial = 0; trial < 32 && !detected; ++trial) {
    std::vector<std::uint8_t> c2(kSilentKappa * kNpDhFieldBytes);
    std::vector<std::uint8_t> pk2(kSilentKappa * kNpDhFieldBytes);
    std::vector<std::uint8_t> e2(kSilentEFrameBytes);
    std::vector<std::uint8_t> chi2(mprime);
    std::vector<std::uint8_t> chk2(kSilentCheckFrameBytes);
    SilentOtReceiver receiver2;
    SilentOtSender sender2;
    CHECK(receiver2.base_ot_step1(m, c2.data()).is_ok());
    CHECK(sender2.base_ot_step1(c2.data(), m, pk2.data()).is_ok());
    CHECK(receiver2.base_ot_step2(pk2.data(), e2.data()).is_ok());
    // 注入：第 5 对的 1 侧 payload 翻转 1 bit（列不一致）。
    e2[5 * 2 * kSilentSeedBytes + kSilentSeedBytes + 3] ^=
        static_cast<std::uint8_t>(0x01);
    CHECK(sender2.base_ot_step2(e2.data()).is_ok());
    CHECK(sender2.kos_make_chi(chi2.data()).is_ok());
    CHECK(receiver2.kos_check(chi2.data(), chk2.data()).is_ok());
    if (sender2.kos_verify(chk2.data()).is_err()) {
      detected = true;
    }
  }
  CHECK(detected);
}

// ---- 5. 与 IKNP 对拍（功能一致性：同 choice 向量，OT 语义双侧满足）----
void test_silent_vs_iknp_consistency() {
  const std::size_t m = 1000;
  std::vector<std::uint8_t> choices(m);
  std::vector<std::uint8_t> msgs0(m * kIknpMsgBytes), msgs1(m * kIknpMsgBytes);
  std::vector<std::uint8_t> out_iknp(m * kIknpMsgBytes), out_silent(m * kSilentMsgBytes);
  auto prg = make_test_prg(22);
  std::vector<std::uint64_t> words(m / 64 + 1 + (m * 32) / 8 + 1);
  prg.fill(words.data(), words.size());
  const auto* wb = reinterpret_cast<const std::uint8_t*>(words.data());
  for (std::size_t i = 0; i < m; ++i) {
    choices[i] = static_cast<std::uint8_t>(wb[i] & 1u);
  }
  for (std::size_t i = 0; i < m * kIknpMsgBytes; ++i) {
    msgs0[i] = wb[m + i];
    msgs1[i] = wb[m + m * kIknpMsgBytes + i];
  }
  // 两种实现各跑（同 choices/msgs）。
  Status st_i = iknp_joint_ot(choices.data(), m, msgs0.data(), msgs1.data(), out_iknp.data());
  Status st_s =
      silent_ot_joint_ot(choices.data(), m, msgs0.data(), msgs1.data(), out_silent.data());
  CHECK(st_i.is_ok());
  CHECK(st_s.is_ok());
  if (st_i.is_ok() && st_s.is_ok()) {
    for (std::size_t i = 0; i < m; ++i) {
      const std::uint8_t* expect = (choices[i] == 0)
                                       ? msgs0.data() + i * kIknpMsgBytes
                                       : msgs1.data() + i * kIknpMsgBytes;
      // IKNP：OT 语义。
      if (std::memcmp(out_iknp.data() + i * kIknpMsgBytes, expect, kIknpMsgBytes) != 0) {
        std::fprintf(stderr, "ot_silent_test: iknp leg mismatch at %zu\n", i);
        ++g_failures;
        return;
      }
      // Silent：OT 语义（功能一致性——payload 值不必与 IKNP 相同：
      // 两协议掩码流独立，数值一致性无意义；两侧各自满足
      // "receiver 得 m_{c_i}" 即对拍通过）。
      if (std::memcmp(out_silent.data() + i * kSilentMsgBytes, expect, kSilentMsgBytes) != 0) {
        std::fprintf(stderr, "ot_silent_test: silent leg mismatch at %zu (c=%u)\n", i,
                     static_cast<unsigned>(choices[i]));
        ++g_failures;
        return;
      }
    }
  }
}

// ---- 6. 离线通信量对比（§2.3 验证口径，打印实测数字）----
void test_print_comm_comparison() {
  for (std::size_t m : {static_cast<std::size_t>(1000), static_cast<std::size_t>(10000)}) {
    const std::size_t mprime_i = m + kKosCheckRows;
    const std::size_t iknp_e = kIknpKappa * 2 * ((mprime_i + 7) / 8);
    const std::size_t silent_e = kSilentEFrameBytes;
    // 其余帧（C/PK DH、χ/check、在线 y）：两协议相同或同阶——只对 e 帧
    // 计差（离线主要差异项；DH 帧两协议同为 κ×256×2）。
    std::printf(
        "ot_silent_test: offline comm (e_frame): m=%zu IKNP=%zuB Silent=%zuB ratio=%.1fx\n",
        m, iknp_e, silent_e,
        static_cast<double>(iknp_e) / static_cast<double>(silent_e));
    // 断言：silent 恒定；m=1000 时 ≥ 9x（§2.3 "1 个数量级"的保守下界）。
    CHECK(silent_e == 4096);
    if (m == 1000) {
      CHECK(iknp_e > silent_e * 9);
    }
  }
}

}  // namespace

int main() {
  test_silent_two_party_offline();
  test_silent_chosen_batch_1000();
  test_silent_raw_correlate();
  test_silent_kos_paths();
  test_silent_vs_iknp_consistency();
  test_print_comm_comparison();
  if (g_failures == 0) {
    std::printf("ot_silent_test: PASS (all cases)\n");
    return 0;
  }
  std::printf("ot_silent_test: FAIL (%d)\n", g_failures);
  return 1;
}
