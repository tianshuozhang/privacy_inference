// crypto/prg/aes_neon.cpp —— AES-128 NEON 后端（ARM Cryptography Extensions）
//
// 编译目标宏直接启用（aarch64 上 CE 必有，development-plan.md §6.1-3；
// coding-standard §7.2）；x86 上本 TU 编译为空（AVX2 后端 M2 落地）。
//
// 指令语义（ARM ARM，经指令级探针实证）：
//   AESE(a, b) = SR(SB(a ^ b))   ——AddRoundKey 在 SubBytes **前**，SR 列主序
//   AESMC(x)   = MC(x)           ——列主序 MixColumns
//
// 标准 AES-128 链（FIPS-197）：in ^rk0 → SB SR MC → ^rk1 → SB SR MC → …
// → ^rk9 → SB SR → ^rk10 → out。按"ARK 归入下一组"重排：
//   state = in;
//   r = 0..8: state = MC(SR(SB(state ^ rk_r)));   // = AESE(rk_r) + AESMC
//   state = SR(SB(state ^ rk_9));                 // = AESE(rk_9)（无 MC）
//   out = state ^ rk_10;                          // 终轮 ARK（普通 XOR）
//
// CT 说明：本后端是 CT 完整验证对象（ct-grind/dudect 用例针对本路径；
// docs/ct-inventory.md 已登记）。
#if defined(__aarch64__)

#include "crypto/prg/aes_neon_impl.h"

#include <arm_neon.h>

#include "utils/secure_wipe.h"

namespace sharea::crypto::prg {

namespace {

// 轮密钥（FIPS-197 大端字）→ 128-bit NEON 向量装载（原始轮密钥，无等效变换）。
// 字节布局 bytes[4c + r] = state[r][c]（列主序，与 aes_ref.cpp 一致）。
inline uint8x16_t load_round_key(const Aes128RoundKeys& rk, std::size_t round) noexcept {
  alignas(16) std::uint8_t bytes[kAesBlockSize];
  const std::uint32_t w0 = rk.word(round, 0);
  const std::uint32_t w1 = rk.word(round, 1);
  const std::uint32_t w2 = rk.word(round, 2);
  const std::uint32_t w3 = rk.word(round, 3);
  bytes[0] = static_cast<std::uint8_t>(w0 >> 24);
  bytes[1] = static_cast<std::uint8_t>(w0 >> 16);
  bytes[2] = static_cast<std::uint8_t>(w0 >> 8);
  bytes[3] = static_cast<std::uint8_t>(w0);
  bytes[4] = static_cast<std::uint8_t>(w1 >> 24);
  bytes[5] = static_cast<std::uint8_t>(w1 >> 16);
  bytes[6] = static_cast<std::uint8_t>(w1 >> 8);
  bytes[7] = static_cast<std::uint8_t>(w1);
  bytes[8] = static_cast<std::uint8_t>(w2 >> 24);
  bytes[9] = static_cast<std::uint8_t>(w2 >> 16);
  bytes[10] = static_cast<std::uint8_t>(w2 >> 8);
  bytes[11] = static_cast<std::uint8_t>(w2);
  bytes[12] = static_cast<std::uint8_t>(w3 >> 24);
  bytes[13] = static_cast<std::uint8_t>(w3 >> 16);
  bytes[14] = static_cast<std::uint8_t>(w3 >> 8);
  bytes[15] = static_cast<std::uint8_t>(w3);
  return vld1q_u8(bytes);
}

}  // namespace

void aes128_encrypt_block_neon(const Aes128RoundKeys& rk,
                               const std::uint8_t in[kAesBlockSize],
                               std::uint8_t out[kAesBlockSize]) noexcept {
  // 标准 AES 链按 ARK 前置分组（AESE 语义 SR(SB(x ^ k))，见文件头）：
  //   state = in;
  //   r = 0..8: state = MC(SR(SB(state ^ rk_r)));   // AESE + AESMC
  //   state = SR(SB(state ^ rk_9));                 // AESE（无 MC）
  //   out = state ^ rk_10;                           // 终轮 ARK（普通 XOR）
  uint8x16_t state = vld1q_u8(in);
  for (std::size_t round = 0; round + 1 < kAes128Rounds; ++round) {
    state = vaeseq_u8(state, load_round_key(rk, round));
    state = vaesmcq_u8(state);
  }
  state = vaeseq_u8(state, load_round_key(rk, kAes128Rounds - 1));
  state = veorq_u8(state, load_round_key(rk, kAes128Rounds));
  vst1q_u8(out, state);
}

void aes128_ctr_xor_neon(const Aes128RoundKeys& rk, const std::uint8_t counter[kAesBlockSize],
                         std::uint64_t n_blocks, std::uint8_t* io) noexcept {
  // 计数器段（大端）：与 aes_ref.cpp 的 ctr 路径相同推进语义（全 128-bit +b）。
  std::uint32_t c0 = 0;
  std::uint32_t c1 = 0;
  std::uint32_t c2 = 0;
  std::uint32_t c3 = 0;
  for (int i = 0; i < 4; ++i) {
    c0 = (c0 << 8) | counter[i];
    c1 = (c1 << 8) | counter[4 + i];
    c2 = (c2 << 8) | counter[8 + i];
    c3 = (c3 << 8) | counter[12 + i];
  }
  alignas(16) std::uint8_t block_in[kAesBlockSize];
  alignas(16) std::uint8_t stream[kAesBlockSize];
  for (std::uint64_t b = 0; b < n_blocks; ++b) {
    // SCL_WRAPAROUND: CTR 计数器递增有意环绕（环绕即流重复，周期 2^128）。
    // 全 128-bit +b（与 ref 版相同：低 64 位合并加，进位向高段传播）。
    const std::uint64_t lo = (static_cast<std::uint64_t>(c2) << 32) | c3;
    const std::uint64_t sum = lo + b;  // SCL_WRAPAROUND（环绕有意）
    const std::uint32_t t3 = static_cast<std::uint32_t>(sum);
    const std::uint32_t t2 = static_cast<std::uint32_t>(sum >> 32);
    const std::uint32_t carry_mid = (sum < lo) ? 1u : 0u;  // SCL_CT_PUB: 公开值
    const std::uint32_t t1 = c1 + carry_mid;               // SCL_WRAPAROUND
    const std::uint32_t carry_hi = (t1 < c1) ? 1u : 0u;
    const std::uint32_t t0 = c0 + carry_hi;  // SCL_WRAPAROUND
    // 装载计数器块（大端）。
    block_in[0] = static_cast<std::uint8_t>(t0 >> 24);
    block_in[1] = static_cast<std::uint8_t>(t0 >> 16);
    block_in[2] = static_cast<std::uint8_t>(t0 >> 8);
    block_in[3] = static_cast<std::uint8_t>(t0);
    block_in[4] = static_cast<std::uint8_t>(t1 >> 24);
    block_in[5] = static_cast<std::uint8_t>(t1 >> 16);
    block_in[6] = static_cast<std::uint8_t>(t1 >> 8);
    block_in[7] = static_cast<std::uint8_t>(t1);
    block_in[8] = static_cast<std::uint8_t>(t2 >> 24);
    block_in[9] = static_cast<std::uint8_t>(t2 >> 16);
    block_in[10] = static_cast<std::uint8_t>(t2 >> 8);
    block_in[11] = static_cast<std::uint8_t>(t2);
    block_in[12] = static_cast<std::uint8_t>(t3 >> 24);
    block_in[13] = static_cast<std::uint8_t>(t3 >> 16);
    block_in[14] = static_cast<std::uint8_t>(t3 >> 8);
    block_in[15] = static_cast<std::uint8_t>(t3);
    aes128_encrypt_block_neon(rk, block_in, stream);
    // XOR 到 io（长度契约：n_blocks * 16；调用方外壳已校验）。
    std::uint8_t* dst = io + static_cast<std::size_t>(b) * kAesBlockSize;
    for (std::size_t i = 0; i < kAesBlockSize; ++i) {
      dst[i] = static_cast<std::uint8_t>(dst[i] ^ stream[i]);
    }
  }
  // 流块缓冲擦除（stream 含密钥流）。
  secure_zero(stream, sizeof(stream));
  secure_zero(block_in, sizeof(block_in));
}

// aarch64：单块后端 = NEON CE（DCF 等逐块消费方经 select_block_backend 分发）。
AesBlockFn select_block_backend() noexcept { return aes128_encrypt_block_neon; }

}  // namespace sharea::crypto::prg

#endif  // __aarch64__
