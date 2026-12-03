// crypto/prg/aes_ref.cpp —— AES-128 参考实现（FIPS-197）
//
// 本文件是正确性 oracle（coding-standard §P6），永久保留；性能路径见
// aes_neon.cpp（NEON 后端）。标准 S-box 查表实现，无平台 intrinsic。
//
// CT 说明：SCL_CT 标注按 coding-standard §4.1 要求成对出现；参考实现的
// CT 未做硬件级验证（S-box 查表以密钥派生状态为索引），ct-grind/dudect
// 验证由 NEON 后端承担——docs/ct-inventory.md 已注明。
#include "crypto/prg/aes_ref.h"

#include "utils/secure_wipe.h"

namespace sharea::crypto::prg {

namespace {

// AES S-box（FIPS-197 图 7）。static constexpr：只读数据段，无运行时初始化。
constexpr std::uint8_t kSbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16};

// 轮常量（FIPS-197 §5.2，Rcon[i] = x^{i-1} ∈ GF(2^8)；rcon[0] 未用）。
constexpr std::uint8_t kRcon[11] = {0x00, 0x01, 0x02, 0x04, 0x08, 0x10,
                                   0x20, 0x40, 0x80, 0x1b, 0x36};

// GF(2^8) 一般乘法（FIPS-197 §4.2）：加法即异或；无分支（吸收乘数 bit）。
// 注：操作数是密钥派生状态（秘密相关），但移位/与/或/异或本身无分支；
// 乘数 bit 的"吸收"与双倍后的"高位归约"均用掩码算术实现
// （coding-standard §4.1 写法规则）。
constexpr std::uint8_t gmul(std::uint8_t a, std::uint8_t b) noexcept {
  std::uint8_t p = 0;
  for (int i = 0; i < 8; ++i) {
    // b 最低位为 1 时吸收 a（掩码算术，无分支，§4.1）。
    p = static_cast<std::uint8_t>(p ^ (a & static_cast<std::uint8_t>(-(b & 1u))));
    const std::uint8_t hi = static_cast<std::uint8_t>(a & 0x80u);
    a = static_cast<std::uint8_t>(a << 1);
    a = static_cast<std::uint8_t>(a ^ (0x1b & static_cast<std::uint8_t>(-(hi >> 7))));
    b = static_cast<std::uint8_t>(b >> 1);
  }
  return p;
}

// key expansion 的字旋转/替换（FIPS-197 §5.2 Rotword/SubWord）。
constexpr std::uint32_t sub_word(std::uint32_t w) noexcept {
  return (static_cast<std::uint32_t>(kSbox[(w >> 24) & 0xffu]) << 24) |
         (static_cast<std::uint32_t>(kSbox[(w >> 16) & 0xffu]) << 16) |
         (static_cast<std::uint32_t>(kSbox[(w >> 8) & 0xffu]) << 8) |
         (static_cast<std::uint32_t>(kSbox[w & 0xffu]));
}

constexpr std::uint32_t rot_word(std::uint32_t w) noexcept {
  return (w << 8) | (w >> 24);
}

// 以 little/big-endian 无关的字节序装配（FIPS-197 字 = big-endange 装载：
// w = in[4i]..in[4i+3] 高位在前）。
constexpr std::uint32_t load_be32(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

constexpr void store_be32(std::uint32_t w, std::uint8_t* p) noexcept {
  p[0] = static_cast<std::uint8_t>(w >> 24);
  p[1] = static_cast<std::uint8_t>(w >> 16);
  p[2] = static_cast<std::uint8_t>(w >> 8);
  p[3] = static_cast<std::uint8_t>(w);
}

// ---- State：行主序字节矩阵 state[4][4]（FIPS-197 §3.4：state[r][c] = in[r+4c]）----
//
// 实现选择：直接以字节矩阵为工作形态（教科书式），与 FIPS-197 的伪代码
// 逐行对应（正确性优先，P1；列字位技巧在 NEON 后端由指令天然覆盖）。

struct State {
  std::uint8_t b[4][4];  // b[r][c]：行 r 列 c。
};

constexpr State load_state(const std::uint8_t* in) noexcept {
  State s;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      s.b[r][c] = in[r + 4 * c];
    }
  }
  return s;
}

constexpr void store_state(const State& s, std::uint8_t* out) noexcept {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      out[r + 4 * c] = s.b[r][c];
    }
  }
}

// SubBytes（FIPS-197 §5.1.1）：逐字节过 S-box。
constexpr State sub_bytes(State s) noexcept {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      s.b[r][c] = kSbox[s.b[r][c]];
    }
  }
  return s;
}

// ShiftRows（FIPS-197 §5.1.2、图 5）：行 r 循环左移 r 字节。
// 行下标/移位量是公开常量（非秘密相关分支）。
constexpr State shift_rows(State s) noexcept {
  for (int r = 1; r < 4; ++r) {
    std::uint8_t t[4];
    for (int c = 0; c < 4; ++c) {
      t[c] = s.b[r][(c + r) % 4];
    }
    for (int c = 0; c < 4; ++c) {
      s.b[r][c] = t[c];
    }
  }
  return s;
}

// MixColumns（FIPS-197 §5.1.3）：列多项式乘 {02,03,01,01} 矩阵。
// 逐字节 gmul（无查表分支；乘数是公开常量）。
constexpr State mix_columns(State s) noexcept {
  for (int c = 0; c < 4; ++c) {
    const std::uint8_t a0 = s.b[0][c];
    const std::uint8_t a1 = s.b[1][c];
    const std::uint8_t a2 = s.b[2][c];
    const std::uint8_t a3 = s.b[3][c];
    s.b[0][c] = static_cast<std::uint8_t>(gmul(a0, 2) ^ gmul(a1, 3) ^ a2 ^ a3);
    s.b[1][c] = static_cast<std::uint8_t>(a0 ^ gmul(a1, 2) ^ gmul(a2, 3) ^ a3);
    s.b[2][c] = static_cast<std::uint8_t>(a0 ^ a1 ^ gmul(a2, 2) ^ gmul(a3, 3));
    s.b[3][c] = static_cast<std::uint8_t>(gmul(a0, 3) ^ a1 ^ a2 ^ gmul(a3, 2));
  }
  return s;
}

// AddRoundKey（FIPS-197 §5.1.4）：state[r][c] ^= 轮密钥字 w[c] 的第 r 字节
// （w 高位在前对应行 0..3，与 key expansion 的字装载一致）。
constexpr State add_round_key(State s, std::uint32_t w0, std::uint32_t w1, std::uint32_t w2,
                              std::uint32_t w3) noexcept {
  const std::uint32_t w[4] = {w0, w1, w2, w3};
  for (int c = 0; c < 4; ++c) {
    s.b[0][c] = static_cast<std::uint8_t>(s.b[0][c] ^ (w[c] >> 24));
    s.b[1][c] = static_cast<std::uint8_t>(s.b[1][c] ^ (w[c] >> 16));
    s.b[2][c] = static_cast<std::uint8_t>(s.b[2][c] ^ (w[c] >> 8));
    s.b[3][c] = static_cast<std::uint8_t>(s.b[3][c] ^ w[c]);
  }
  return s;
}

}  // namespace

Aes128RoundKeys Aes128RoundKeys::expand(const std::uint8_t* key) noexcept {
  SecureBuffer<std::uint32_t, 44> w;
  w.resize(44);
  // w[0..3] = 密钥字（FIPS-197 §5.2）。
  for (std::size_t i = 0; i < 4; ++i) {
    w[i] = load_be32(key + 4 * i);
  }
  // w[4..43]：temp = SubWord(RotWord(w[i-1])) ^ Rcon[i/4]（i ≡ 0 mod 4 时）。
  for (std::size_t i = 4; i < 44; ++i) {
    std::uint32_t temp = w[i - 1];
    if (i % 4 == 0) {
      // SCL_CT_PUB: 分支条件 i 是公开循环计数（非秘密数据）。
      temp = sub_word(rot_word(temp)) ^ (static_cast<std::uint32_t>(kRcon[i / 4]) << 24);
    }
    w[i] = w[i - 4] ^ temp;
  }
  return Aes128RoundKeys(std::move(w));
}

void aes128_encrypt_block_ref(const Aes128RoundKeys& rk, const std::uint8_t in[kAesBlockSize],
                              std::uint8_t out[kAesBlockSize]) noexcept {
  State s = load_state(in);
  // 初始轮密钥加（FIPS-197 §5.1 轮 0）。
  s = add_round_key(s, rk.word(0, 0), rk.word(0, 1), rk.word(0, 2), rk.word(0, 3));
  // 主轮 1..9：SubBytes → ShiftRows → MixColumns → AddRoundKey。
  for (std::size_t round = 1; round < kAes128Rounds; ++round) {
    s = sub_bytes(s);
    s = shift_rows(s);
    s = mix_columns(s);
    s = add_round_key(s, rk.word(round, 0), rk.word(round, 1), rk.word(round, 2),
                      rk.word(round, 3));
  }
  // 终轮 10：无 MixColumns（FIPS-197 §5.1）。
  s = sub_bytes(s);
  s = shift_rows(s);
  s = add_round_key(s, rk.word(kAes128Rounds, 0), rk.word(kAes128Rounds, 1),
                    rk.word(kAes128Rounds, 2), rk.word(kAes128Rounds, 3));
  store_state(s, out);
}

void aes128_ctr_xor_ref(const Aes128RoundKeys& rk, const std::uint8_t counter[kAesBlockSize],
                        std::uint64_t n_blocks, std::uint8_t* io) noexcept {
  // 计数器布局（与 NIST SP 800-38A CTR 对拍约定一致，prg.h 文档）：初始
  // counter 的 16 字节为大端，逐块 +1 作用于最低 32 位（整块 128-bit +1 的
  // 低半部分；SP 800-38A F.5 系列向量按 1 递增计数器块）。
  // 计数器寄存器：三个 32-bit 段（低段逐块 +1，进位向高段传播——SP 800-38A
  // 标准计数器递增语义，全 128-bit 大端 +1）。
  std::uint32_t c0 = load_be32(counter);
  std::uint32_t c1 = load_be32(counter + 4);
  std::uint32_t c2 = load_be32(counter + 8);
  std::uint32_t c3 = load_be32(counter + 12);
  std::uint8_t block_in[kAesBlockSize];
  std::uint8_t stream[kAesBlockSize];
  for (std::uint64_t b = 0; b < n_blocks; ++b) {
    // SCL_WRAPAROUND: CTR 计数器递增有意环绕（128-bit 计数器空间环绕是
    // PRG 语义的一部分；环绕即重复流，由调用方保证 n_blocks 不超周期）。
    // 全 128-bit +b：低 64 位合并加（b 是块索引，公开值），进位向高段传播。
    const std::uint64_t lo = (static_cast<std::uint64_t>(c2) << 32) | c3;
    const std::uint64_t sum = lo + b;  // SCL_WRAPAROUND（环绕有意）
    const std::uint32_t t3 = static_cast<std::uint32_t>(sum);
    const std::uint32_t t2 = static_cast<std::uint32_t>(sum >> 32);
    const std::uint32_t carry_mid = (sum < lo) ? 1u : 0u;  // SCL_CT_PUB: 公开值
    std::uint32_t t1 = c1 + carry_mid;                    // SCL_WRAPAROUND
    const std::uint32_t carry_hi = (t1 < c1) ? 1u : 0u;
    const std::uint32_t t0 = c0 + carry_hi;  // SCL_WRAPAROUND
    // 装载当前计数器块（大端 16 字节）。
    store_be32(t0, block_in);
    store_be32(t1, block_in + 4);
    store_be32(t2, block_in + 8);
    store_be32(t3, block_in + 12);
    aes128_encrypt_block_ref(rk, block_in, stream);
    // XOR 到 io（io 长度 = n_blocks * 16；长度契约由调用方保证，外壳已校验）。
    std::uint8_t* dst = io + static_cast<std::size_t>(b) * kAesBlockSize;
    for (std::size_t i = 0; i < kAesBlockSize; ++i) {
      dst[i] = static_cast<std::uint8_t>(dst[i] ^ stream[i]);
    }
  }
  // 流块缓冲擦除（stream 含密钥流；block_in 是公开计数器，一并擦除无妨）。
  secure_zero(stream, sizeof(stream));
  secure_zero(block_in, sizeof(block_in));
}

#if !defined(__aarch64__) && !(defined(__x86_64__) && defined(__AES__))
// 非 aarch64 且 x86_64 无 AES-NI 标记（__AES__ 未定义）：单块后端 = 参考
// 实现（x86 有 AES-NI 时 aes_avx2.cpp 承担——那里定义同签名分发分支）。
AesBlockFn select_block_backend() noexcept { return aes128_encrypt_block_ref; }
#endif

}  // namespace sharea::crypto::prg
