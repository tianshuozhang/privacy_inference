// crypto/ot/base_ot.h —— Naor-Pinkas 1-out-of-2 Base OT（development-plan.md §6.1-6；
// coding-standard.md §4.2/§4.3/§4.6）
//
// 职责宪章（§5.2）：crypto/ot 提供批量 OT——**不知道 MatMul 是什么**。
//
// ============ 协议（Naor-Pinkas 两消息 1-out-of-2 OT，DDH） ============
//
// 群：素数域 F_p 的 QR 子群——p 为 2048-bit 安全素数（p = 2q+1，q 素数），
// 生成元 g = 2² = 4 ∈ QR（阶 q；群参数为内置定值，生成与验证记录见
// base_ot.cpp 头注）。DH 假设于 QR 子群。
//
// sender 持任意长 payload 对 (m0, m1)（len 字节），receiver 持 choice bit b（秘密）：
//   1. sender:  a ←$ Z_q；C = g^a；发 C；
//   2. receiver: r ←$ Z_q；PK = g^r · C^b；发 PK；
//   3. sender:  k0 = H(PK^a)，k1 = H((C/PK)^a)（16 字节密钥）；
//               KS_b = KDF(k_b, len)（按 payload 长度展开的密钥流）；
//               e0 = m0 ⊕ KS_0，e1 = m1 ⊕ KS_1；发 (e0, e1)；
//   4. receiver: T = C^r（持 r 可算）；
//               b=0 ⇒ PK = g^r ⇒ PK^a = g^{ar} = C^r = T ⇒ k0 = H(T)；
//               b=1 ⇒ PK = g^{r+a} ⇒ C/PK = g^{-r} ⇒ (C/PK)^a = g^{-ar} = T^{-1}
//                     ⇒ k1 = H(T^{-1})；
//               m_b = e_b ⊕ KDF(H(T^{1-2b}), len)（b=0: T；b=1: T^{-1}）。
//
// 一致性（receiver 可解密 m_b）：如上逐步验证。
// 安全性（semi-honest，M1 契约）：
// - choice 隐藏：r 均匀 ⇒ PK = g^r·C^b 与 b 统计独立（完美隐藏）；
// - m_{1-b} 隐藏：receiver 无 a，PK^a 与 (C/PK)^a 在 DDH 下不可计算——计算性隐藏。
//
// ============ 实现决策（任务书 A-1，PROGRESS 决策日志） ============
// - DH 运算：OpenSSL BN（NCS 实测可用：OpenSSL 1.1.1m；Apache-2.0 兼容
//   依赖决策记录）；
// - 用途：仅离线 bootstrap（IKNP 用 128 对、payload = m'-bit 列），性能不
//   敏感（P6 正确性优先）；
// - payload 变长（len 字节，len ≤ 2^16：IKNP 列长上界 m' ≤ 65536 bit 时
//   一次成对；更长列由 IKNP 层分多对处理——M2 优化，M1 上界记录）。
//
// 接口模式（依赖方向，任务书与 check-deps 规则 1）：本头**不 include
// runtime/channel**——crypto 零上层依赖。网络收发由调用方（sim 层/
// ops/backends）经 IChannel 传递缓冲；本模块 API 为**纯缓冲区**协议：
//   receiver: recv_step1_make_pk(c) -> pk；recv_step2_open(e0, e1, len) -> m_b
//   sender:   send_step1_make_c() -> c；send_step2_encrypt(pk, m0, m1, len, e0, e1)
// 交换顺序（调用方）：C → PK → (e0, e1)（三帧）。
//
// 密钥存储（§4.2）：秘密指数一律 SecureBuffer；随机性（§4.3）：a、r 经
// Prg 生成（Prg 是唯一合法随机源）。
#ifndef SHAREA_CRYPTO_OT_BASE_OT_H_
#define SHAREA_CRYPTO_OT_BASE_OT_H_

#include <cstddef>
#include <cstdint>

#include "crypto/prg/prg.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::ot {

// 群参数字节数（p 为 2048-bit：C/PK 编码 256 字节大端）。
inline constexpr std::size_t kNpDhFieldBytes = 256;
// NP 单对 payload 长度上界（字节）：IKNP 列 ≤ 65536 bit = 8192 字节内单对直达。
inline constexpr std::size_t kNpMaxPayloadBytes = 8192;

// ---- Receiver（choice 方；秘密：b, r）----
class NpReceiver {
public:
  // b：choice bit（秘密——类内对 b 的分支仅存在于公钥协议非热路径，
  // e_b 选择用掩码算术；详见 .cpp CT 注记）。
  explicit NpReceiver(std::uint8_t b) noexcept;

  NpReceiver(const NpReceiver&) = delete;
  NpReceiver& operator=(const NpReceiver&) = delete;
  NpReceiver(NpReceiver&&) noexcept = default;
  NpReceiver& operator=(NpReceiver&&) noexcept = default;
  ~NpReceiver() = default;  // SecureBuffer 析构自动擦除

  // 协议第 2 步：PK = g^r · C^b（输入 C：kNpDhFieldBytes 字节；输出 pk 同宽）。
  [[nodiscard]] Status recv_step1_make_pk(const std::uint8_t* c, std::uint8_t* pk);

  // 协议第 4 步：m_b = e_b ⊕ KDF(H(T^{1-2b}), len)，T = C^r。
  // e_b 选择为掩码算术（无 if(b)，§4.1 写法规则）。
  [[nodiscard]] Status recv_step2_open(const std::uint8_t* e0, const std::uint8_t* e1,
                                       std::size_t len, std::uint8_t* out);

private:
  std::uint8_t m_b;  // choice bit（秘密；仅进掩码算术/公钥非热路径分支）
  sharea::SecureBuffer<std::uint8_t, kNpDhFieldBytes> m_r;  // 秘密指数 r
  sharea::SecureBuffer<std::uint8_t, kNpDhFieldBytes> m_c;  // C 缓存（公开值）
};

// ---- Sender（持 (m0, m1)；秘密：a）----
class NpSender {
public:
  NpSender() noexcept;

  NpSender(const NpSender&) = delete;
  NpSender& operator=(const NpSender&) = delete;
  NpSender(NpSender&&) noexcept = default;
  NpSender& operator=(NpSender&&) noexcept = default;
  ~NpSender() = default;

  // 协议第 1 步：C = g^a（输出 c：kNpDhFieldBytes 字节）。
  [[nodiscard]] Status send_step1_make_c(std::uint8_t* c);

  // 协议第 3 步：KS_i = KDF(H(PK^a or (C/PK)^a), len)；e_i = m_i ⊕ KS_i。
  [[nodiscard]] Status send_step2_encrypt(const std::uint8_t* pk, const std::uint8_t* m0,
                                          const std::uint8_t* m1, std::size_t len,
                                          std::uint8_t* e0, std::uint8_t* e1);

private:
  sharea::SecureBuffer<std::uint8_t, kNpDhFieldBytes> m_a;  // 秘密指数 a
};

// ---- 批封装：n 对 Base OT（每对独立实例；单进程联合测试入口）----
//
// payload 长度统一 len（n 对同长——IKNP 列场景即如此）。
// 输入：choices（n 字节 0/1）、m0s/m1s（n*len）；
// 输出：out_mb（n*len：receiver 解出的 m_{b_i}）。
// （sender 侧密钥流不需要单独输出：sender 自己持 m0/m1 与 e——
// IKNP 的 base OT 用法见 iknp.h：IKNP 经三步接口分离调用，不走本封装。）
[[nodiscard]] Status np_base_ot_batch(const std::uint8_t* choices, std::size_t n,
                                       std::size_t len, const std::uint8_t* m0s,
                                       const std::uint8_t* m1s, std::uint8_t* out_mb);

}  // namespace sharea::crypto::ot

#endif  // SHAREA_CRYPTO_OT_BASE_OT_H_
