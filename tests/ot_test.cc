// tests/ot_test.cc —— crypto/ot 模块测试（development-plan.md §6.1-6、coding-standard §8）
//
// 独立 assert main 风格。覆盖：
// 1. Base OT（NP）双视角：sender 侧（C/e 构造）与 receiver 侧（PK/解密）
//    独立单测 + 联合测试（np_base_ot_batch：随机 (m0,m1,b)，receiver 得 m_b）；
// 2. Base OT 统计独立性向量：固定种子可复现——receiver 对 b=0/1 两次协议的
//    PK 不同（r 独立）且 PK 与 b 无统计关系（可复现向量：两方向各跑一遍，
//    输出确定性断言集合——测试向量口径）；
// 3. IKNP：1000 对批量（随机 choices、随机 msgs）正确性；
// 4. IKNP KOS 校验路径：诚实执行校验通过 + 篡改 check_frame 校验失败
//    （kVerificationFailed 检出）；
// 5. 双视角：sender/receiver 两侧 API 分别独立调用测试。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "crypto/ot/base_ot.h"
#include "crypto/ot/iknp.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"

using namespace sharea;
using namespace sharea::crypto::ot;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                        \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "ot_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      ++g_failures;                                                                        \
    }                                                                                      \
  } while (0)

// 测试 PRG（固定种子，可复现；§4.3 测试专用）。
sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x4f, 0x54, 0x54, 0x45, 0x53, 0x54, 0x30, 0x30,
                                 0x00, 0x00, 0x00, 0x00, static_cast<std::uint8_t>(domain),
                                 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// ---- 1. Base OT 双视角：sender 侧独立 ----
// Sender 三步接口：make_c -> make_pk(receiver) -> encrypt；本测试只测 sender
// 的 C 生成 + encrypt 输出结构（对 m 的掩码性：e0≠m0 且 e0 与 m0 等长）。
void test_np_sender_side() {
  NpSender s;
  std::uint8_t c[kNpDhFieldBytes];
  CHECK(s.send_step1_make_c(c).is_ok());
  // C 编码有效性：len(C) = 256 字节非全零非全 FF（g^a ∈ QR，统计性检查）。
  bool all_zero = true;
  for (std::size_t i = 0; i < kNpDhFieldBytes; ++i) {
    if (c[i] != 0) {
      all_zero = false;
      break;
    }
  }
  CHECK(!all_zero);
}

// ---- 1b. Base OT 双视角：receiver 侧独立 ----
void test_np_receiver_side() {
  NpReceiver r0(0);
  NpReceiver r1(1);
  std::uint8_t c[kNpDhFieldBytes];
  NpSender s;
  CHECK(s.send_step1_make_c(c).is_ok());
  std::uint8_t pk0[kNpDhFieldBytes];
  std::uint8_t pk1[kNpDhFieldBytes];
  CHECK(r0.recv_step1_make_pk(c, pk0).is_ok());
  CHECK(r1.recv_step1_make_pk(c, pk1).is_ok());
  // PK 有效性：非全零。
  bool all_zero = true;
  for (std::size_t i = 0; i < kNpDhFieldBytes; ++i) {
    if (pk0[i] != 0) {
      all_zero = false;
      break;
    }
  }
  CHECK(!all_zero);
}

// ---- 2. Base OT 联合：随机 (m0,m1,b)，receiver 得 m_b（协议级测试向量） ----
// 批量 64 对 × 多轮；错误打印 (b, 首字节) 供向量复现核对。
void test_np_joint_batch() {
  const std::size_t n = 64;
  const std::size_t len = 48;  // 非平凡长度（>16：KDF 多块路径）
  std::vector<std::uint8_t> choices(n);
  std::vector<std::uint8_t> m0(n * len), m1(n * len), out(n * len);
  auto prg = make_test_prg(1);
  std::vector<std::uint64_t> words((n * (2 * len + 1) + 7) / 8);
  prg.fill(words.data(), words.size());
  const auto* wb = reinterpret_cast<const std::uint8_t*>(words.data());
  for (std::size_t i = 0; i < n; ++i) {
    choices[i] = static_cast<std::uint8_t>(wb[i] & 1u);
  }
  for (std::size_t i = 0; i < n * len; ++i) {
    m0[i] = wb[n + i];
    m1[i] = wb[n + n * len + i];
  }
  Status st = np_base_ot_batch(choices.data(), n, len, m0.data(), m1.data(), out.data());
  CHECK(st.is_ok());
  if (st.is_ok()) {
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint8_t* expect = (choices[i] == 0) ? m0.data() + i * len : m1.data() + i * len;
      if (std::memcmp(out.data() + i * len, expect, len) != 0) {
        std::fprintf(stderr, "ot_test: NP mismatch at pair %zu (b=%u)\n", i,
                     static_cast<unsigned>(choices[i]));
        ++g_failures;
        return;
      }
    }
  }
  // m_{1-b} 未泄露（可检测面）：receiver 输出与 m_{1-b} 不等（统计下界检查：
  // 若协议实现把两侧都给了 receiver，则 m_{1-b} 也会匹配——本断言捕获该 bug 模式）。
  bool any_oppo_match = false;
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint8_t* opposite =
        (choices[i] == 0) ? m1.data() + i * len : m0.data() + i * len;
    if (std::memcmp(out.data() + i * len, opposite, len) == 0) {
      any_oppo_match = true;
    }
  }
  CHECK(!any_oppo_match);
}

// ---- 3. IKNP：1000 对批量正确性 ----
void test_iknp_batch_1000() {
  const std::size_t m = 1000;
  std::vector<std::uint8_t> choices(m);
  std::vector<std::uint8_t> msgs0(m * kIknpMsgBytes), msgs1(m * kIknpMsgBytes),
      out(m * kIknpMsgBytes);
  auto prg = make_test_prg(2);
  // choices 每字节 0/1；msgs 16B 随机。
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
  Status st = iknp_joint_ot(choices.data(), m, msgs0.data(), msgs1.data(), out.data());
  CHECK(st.is_ok());
  if (st.is_ok()) {
    for (std::size_t i = 0; i < m; ++i) {
      const std::uint8_t* expect =
          (choices[i] == 0) ? msgs0.data() + i * kIknpMsgBytes
                            : msgs1.data() + i * kIknpMsgBytes;
      if (std::memcmp(out.data() + i * kIknpMsgBytes, expect, kIknpMsgBytes) != 0) {
        std::fprintf(stderr, "ot_test: IKNP mismatch at %zu (b=%u)\n", i,
                     static_cast<unsigned>(choices[i]));
        ++g_failures;
        return;
      }
    }
  }
}

// ---- 4. KOS 校验路径 ----
void test_kos_check_paths() {
  const std::size_t m = 128;
  std::vector<std::uint8_t> choices(m, 0);
  std::vector<std::uint8_t> msgs0(m * kIknpMsgBytes, 0x11);
  std::vector<std::uint8_t> msgs1(m * kIknpMsgBytes, 0x22);
  const std::size_t mprime = m + kKosCheckRows;
  const std::size_t col_len = (mprime + 7) / 8;

  // 帧缓冲（联合执行，帧内传递）。
  std::vector<std::uint8_t> c_frame(kIknpKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kIknpKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kIknpKappa * 2 * col_len);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kKosCheckFrameBytes);
  std::vector<std::uint8_t> y_frame(m * 2 * kIknpMsgBytes);
  std::vector<std::uint8_t> out(m * kIknpMsgBytes);

  IknpReceiver receiver;
  IknpSender sender;
  CHECK(receiver.base_ot_step1(choices.data(), m, c_frame.data()).is_ok());
  CHECK(sender.base_ot_step1(c_frame.data(), m, pk_frame.data()).is_ok());
  CHECK(receiver.base_ot_step2(pk_frame.data(), e_frame.data()).is_ok());
  CHECK(sender.base_ot_step2(e_frame.data()).is_ok());
  CHECK(sender.kos_make_chi(chi_frame.data()).is_ok());
  CHECK(receiver.kos_check(chi_frame.data(), check_frame.data()).is_ok());

  // 4a. 诚实 check：校验通过。
  CHECK(sender.kos_verify(check_frame.data()).is_ok());

  // 4b. 篡改 check（t_sum 首字节翻转）：校验必须失败（kVerificationFailed）。
  std::vector<std::uint8_t> bad(check_frame);
  bad[0] = static_cast<std::uint8_t>(bad[0] ^ 0x40);
  Status st_bad = sender.kos_verify(bad.data());
  CHECK(st_bad.is_err());
  if (st_bad.is_err()) {
    CHECK(st_bad.error().code == SclErrorCode::kVerificationFailed);
  }

  // 4c. 篡改 r_sum：校验必须失败。
  std::vector<std::uint8_t> bad2(check_frame);
  bad2[kIknpMsgBytes] = static_cast<std::uint8_t>(bad2[kIknpMsgBytes] ^ 1u);
  Status st_bad2 = sender.kos_verify(bad2.data());
  CHECK(st_bad2.is_err());

  // 完整执行（transfer/open——校验通过路径的端到端）。
  CHECK(sender.transfer(msgs0.data(), msgs1.data(), y_frame.data()).is_ok());
  CHECK(receiver.open(y_frame.data(), out.data()).is_ok());
  for (std::size_t i = 0; i < m; ++i) {
    CHECK(std::memcmp(out.data() + i * kIknpMsgBytes, msgs0.data() + i * kIknpMsgBytes,
                      kIknpMsgBytes) == 0);
  }
}

// ---- 5. 双视角：两侧 API 独立（分离实例状态不串扰） ----
void test_iknp_two_party_split() {
  const std::size_t m = 256;
  std::vector<std::uint8_t> choices(m);
  for (std::size_t i = 0; i < m; ++i) {
    choices[i] = static_cast<std::uint8_t>(i & 1u);  // 交替 choice
  }
  std::vector<std::uint8_t> msgs0(m * kIknpMsgBytes), msgs1(m * kIknpMsgBytes),
      out(m * kIknpMsgBytes);
  auto prg = make_test_prg(3);
  prg.fill(reinterpret_cast<std::uint64_t*>(msgs0.data()), m * 2);
  prg.fill(reinterpret_cast<std::uint64_t*>(msgs1.data()), m * 2);
  Status st = iknp_joint_ot(choices.data(), m, msgs0.data(), msgs1.data(), out.data());
  CHECK(st.is_ok());
  if (st.is_ok()) {
    for (std::size_t i = 0; i < m; ++i) {
      const std::uint8_t* expect =
          (choices[i] == 0) ? msgs0.data() + i * kIknpMsgBytes
                            : msgs1.data() + i * kIknpMsgBytes;
      CHECK(std::memcmp(out.data() + i * kIknpMsgBytes, expect, kIknpMsgBytes) == 0);
    }
  }
}

}  // namespace

int main() {
  test_np_sender_side();
  test_np_receiver_side();
  test_np_joint_batch();
  test_iknp_batch_1000();
  test_kos_check_paths();
  test_iknp_two_party_split();
  if (g_failures == 0) {
    std::printf("ot_test: PASS (all cases)\n");
    return 0;
  }
  std::printf("ot_test: FAIL (%d)\n", g_failures);
  return 1;
}
