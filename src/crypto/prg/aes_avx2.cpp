// crypto/prg/aes_avx2.cpp —— AES-128 AES-NI 后端（x86_64：_mm_aesenc_si128）
//
// 编译目标宏直接启用（x86_64 且 AES-NI 可用——GCC/Clang -maes 标记 __AES__；
// CMake check_cxx_source_compiles 探测后对本文传 -maes，探测失败的 x86 工具链
// 与 aarch64 上本 TU 编译为空——回落参考实现/NEON 后端）。
//
// 指令语义（Intel SDM Vol.2）：
//   AESENC(a, k)  = SR(MC(SB(a))) ^ k   ——AddRoundKey 在轮函数**后**
//   AESENCLAST(a, k) = SR(SB(a)) ^ k    ——末轮无 MixColumns
// 注意与 ARM AESE 的语义差异（AddRoundKey 位置不同——aes_neon.cpp 头注）：
// x86 链按"轮密钥后置"直排（无需 ARM 版的 ARK 前置重排）：
//   state = in ^ rk_0;
//   r = 1..9: state = AESENC(state, rk_r);   // SR(MC(SB(state))) ^ rk_r
//   out = AESENCLAST(state, rk_10);          // SR(SB(state)) ^ rk_10
//
// 正确性验证（如实声明，见 aes_avx2_impl.h 头注）：本地 NCS 是 aarch64 无法
// 跑本路径；x86 上 select_block_backend/select_ctr_backend 分发到本后端后，
// prg_test 的 NIST KAT（FIPS-197 C.1 + SP 800-38A F.5.1）自动验证，
// GitHub Actions x86 CI（ci.yml）是本实现的正确性门。
//
// CT 说明：本后端无查表（AES 轮函数由 AES-NI 指令完成，无秘密相关分支/
// 内存索引）；ct-grind/dudect 硬件级验证由 CI x86 门承担（本地 aarch64
// 无法运行本路径，docs/ct-inventory.md 登记）。
#if defined(__x86_64__) && defined(__AES__)

#include "crypto/prg/aes_avx2_impl.h"

#include <emmintrin.h>  // _mm_load_si128/_mm_store_si128（SSE2，AES-NI 基础）
#include <smmintrin.h>  // _mm_xor_si128（SSE4.1；AES-NI 头的前置依赖）
#include <wmmintrin.h>  // _mm_aesenc_si128/_mm_aesenclast_si128（AES-NI）

#include "utils/secure_wipe.h"

namespace sharea::crypto::prg {

namespace {

// 轮密钥（FIPS-197 大端字）→ 128-bit 向量装载（原始轮密钥，无等效变换）。
// 字节布局 bytes[4c + r] = state[r][c]（列主序，与 aes_ref.cpp/aes_neon.cpp
// 一致——AES-NI AESENC 的 State 字节序即 FIPS-197 标准字节序）。
inline __m128i load_round_key(const Aes128RoundKeys& rk, std::size_t round) noexcept {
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
  return _mm_load_si128(reinterpret_cast<const __m128i*>(bytes));
}

}  // namespace

void aes128_encrypt_block_avx2(const Aes128RoundKeys& rk,
                               const std::uint8_t in[kAesBlockSize],
                               std::uint8_t out[kAesBlockSize]) noexcept {
  // x86 AES-NI 链（ARK 后置，见文件头）：
  //   state = in ^ rk_0;
  //   r = 1..9: state = AESENC(state, rk_r);
  //   out = AESENCLAST(state, rk_10);
  __m128i state = _mm_xor_si128(
      _mm_load_si128(reinterpret_cast<const __m128i*>(in)), load_round_key(rk, 0));
  for (std::size_t round = 1; round < kAes128Rounds; ++round) {
    state = _mm_aesenc_si128(state, load_round_key(rk, round));
  }
  state = _mm_aesenclast_si128(state, load_round_key(rk, kAes128Rounds));
  _mm_store_si128(reinterpret_cast<__m128i*>(out), state);
}

void aes128_ctr_xor_avx2(const Aes128RoundKeys& rk,
                         const std::uint8_t counter[kAesBlockSize],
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
    // 全 128-bit +b（与 ref/NEON 版相同：低 64 位合并加，进位向高段传播）。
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
    aes128_encrypt_block_avx2(rk, block_in, stream);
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

// x86（AES-NI 可用）：单块后端 = AES-NI（DCF 等逐块消费方经
// select_block_backend 分发；无 AES-NI 时 aes_ref.cpp 回落分支承担）。
AesBlockFn select_block_backend() noexcept { return aes128_encrypt_block_avx2; }

}  // namespace sharea::crypto::prg

#endif  // __x86_64__ && __AES__
