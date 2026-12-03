// tests/prg_test.cc —— PRG 模块测试（development-plan.md §6.1-3、coding-standard §8）
//
// 独立 assert main 风格（GoogleTest 6.1-4 前不引入）。
// 覆盖：
// 1. NIST KAT：FIPS-197 附录 C.1（AES-128 单块）+ SP 800-38A F.5.1（CTR，2 组）；
// 2. CTR 批量展开：同种子同起点可重放；不同种子输出不同；
// 3. derive_child：不同 (domain,index) 流不重叠（前 64 字节不等）；
// 4. NEON vs ref 对拍（aarch64 上跑逐块 bit 一致；x86 上 NEON 不编译，跳过并注明）；
// 5. SecureBuffer 种子析构/move 后清零断言。
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "crypto/prg/aes_ref.h"
#include "crypto/prg/prg.h"
#include "utils/secure_wipe.h"

#if defined(__aarch64__)
#include "crypto/prg/aes_neon_impl.h"
#define SCL_TEST_HAVE_NEON 1
#endif

// x86_64 AES-NI 后端（债务批次 2）：__AES__ 是 -maes 标记（CMake 在 x86_64
// 工具链支持时对 aes_avx2.cpp 传递）；本测试 TU 同样需要 -maes 才能 include
// <wmmintrin.h> 的 AES-NI intrinsic（tests/CMakeLists.txt 对应传递）。
#if defined(__x86_64__) && defined(__AES__)
#include "crypto/prg/aes_avx2_impl.h"
#define SCL_TEST_HAVE_AVX2 1
#endif

using namespace sharea::crypto::prg;

namespace {

int g_failures = 0;

// 断言宏（assert main 风格；失败打印行号与用例名——不含秘密数据，§4.6）。
#define CHECK(cond)                                                      \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "prg_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                      \
    }                                                                    \
  } while (0)

// 字节数组比较（打印差值位置不打印内容——内容可能是密钥流，§4.6）。
bool bytes_equal(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) noexcept {
  return std::memcmp(a, b, n) == 0;
}

// ---- NIST KAT 向量 ----

// FIPS-197 附录 C.1（AES-128）：
// 密钥 000102...0f，明文 00112233 44556677 8899aabb ccddeeff，
// 期望密文 69c4e0d8 6a7b0430 d8cdb780 70b4c55a。
void test_aes128_fips197_c1() {
  const std::uint8_t key[16] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                                 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};
  const std::uint8_t plain[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                   0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
  const std::uint8_t expect[16] = {0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
                                   0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a};
  Aes128RoundKeys rk = Aes128RoundKeys::expand(key);
  std::uint8_t out[16];
  aes128_encrypt_block_ref(rk, plain, out);
  CHECK(bytes_equal(out, expect, 16));
}

// SP 800-38A F.5.1（CTR-AES128.Encrypt）第一块：
// 密钥 2b7e1516 28aed2a6 abf71588 09cf4f3c，
// 初始计数器 f0f1f2f3 f4f5f6f7 f8f9fafb fcfdfeff，
// 明文 6bc1bee2 2e409f96 e93d7e11 7393172a → 密文 874d6191 b620e326 1bef6864
// 990db6ce（期望值经 openssl AES-128-ECB（计数器块）交叉验证）。
void test_ctr_sp800_38a_f51_block1() {
  const std::uint8_t key[16] = {0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
                                 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c};
  const std::uint8_t counter[16] = {0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
                                    0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff};
  const std::uint8_t plain[16] = {0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96,
                                   0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93, 0x17, 0x2a};
  const std::uint8_t expect[16] = {0x87, 0x4d, 0x61, 0x91, 0xb6, 0x20, 0xe3, 0x26,
                                    0x1b, 0xef, 0x68, 0x64, 0x99, 0x0d, 0xb6, 0xce};
  Aes128RoundKeys rk = Aes128RoundKeys::expand(key);
  std::uint8_t io[16];
  std::memcpy(io, plain, 16);
  aes128_ctr_xor_ref(rk, counter, 1, io);
  CHECK(bytes_equal(io, expect, 16));
}

// SP 800-38A F.5.1 第二块（计数器 f0f1f2f3 f4f5f6f7 f8f9fafb fcfdff00）：
// 明文 ae2d8a57 1e03ac9c 9eb76fac 45af8e51 → 密文 9806f66b 7970fdff 8617187b
// b9fffdff。
void test_ctr_sp800_38a_f51_block2() {
  const std::uint8_t key[16] = {0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
                                 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c};
  const std::uint8_t counter[16] = {0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
                                     0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xff, 0x00};
  const std::uint8_t plain[16] = {0xae, 0x2d, 0x8a, 0x57, 0x1e, 0x03, 0xac, 0x9c,
                                   0x9e, 0xb7, 0x6f, 0xac, 0x45, 0xaf, 0x8e, 0x51};
  const std::uint8_t expect[16] = {0x98, 0x06, 0xf6, 0x6b, 0x79, 0x70, 0xfd, 0xff,
                                    0x86, 0x17, 0x18, 0x7b, 0xb9, 0xff, 0xfd, 0xff};
  Aes128RoundKeys rk = Aes128RoundKeys::expand(key);
  std::uint8_t io[16];
  std::memcpy(io, plain, 16);
  aes128_ctr_xor_ref(rk, counter, 1, io);
  CHECK(bytes_equal(io, expect, 16));
}

// SP 800-38A F.5.1 前两块连续（初始计数器，n_blocks=2；第二块计数器自动 +1
// = fcfdff00，验证递增语义）。
void test_ctr_sp800_38a_f51_consecutive() {
  const std::uint8_t key[16] = {0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
                                 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c};
  const std::uint8_t counter[16] = {0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
                                     0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff};
  const std::uint8_t plain[32] = {
      0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96, 0xe9, 0x3d, 0x7e, 0x11, 0x73,
      0x93, 0x17, 0x2a, 0xae, 0x2d, 0x8a, 0x57, 0x1e, 0x03, 0xac, 0x9c, 0x9e, 0xb7,
      0x6f, 0xac, 0x45, 0xaf, 0x8e, 0x51};
  const std::uint8_t expect[32] = {
      0x87, 0x4d, 0x61, 0x91, 0xb6, 0x20, 0xe3, 0x26, 0x1b, 0xef, 0x68, 0x64, 0x99,
      0x0d, 0xb6, 0xce, 0x98, 0x06, 0xf6, 0x6b, 0x79, 0x70, 0xfd, 0xff, 0x86, 0x17,
      0x18, 0x7b, 0xb9, 0xff, 0xfd, 0xff};
  Aes128RoundKeys rk = Aes128RoundKeys::expand(key);
  std::uint8_t io[32];
  std::memcpy(io, plain, 32);
  aes128_ctr_xor_ref(rk, counter, 2, io);
  CHECK(bytes_equal(io, expect, 32));
}

// ---- CTR 批量展开（Prg::fill）----

// 同种子同起点可重放：两次构造（同显式种子）fill 输出一致。
void test_fill_replay() {
  const std::uint8_t seed[16] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                                 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};
  constexpr std::size_t kWords = 64;  // 512 字节（含尾块/非整块路径）
  std::uint64_t a[kWords];
  std::uint64_t b[kWords];
  {
    Prg p(seed);
    p.fill(a, kWords);
  }
  {
    Prg p(seed);
    p.fill(b, kWords);
  }
  CHECK(std::memcmp(a, b, kWords * sizeof(std::uint64_t)) == 0);
}

// 续流语义：一次 fill(64) 与两次 fill(32)+fill(32) 拼接一致（同种子）。
void test_fill_continuation() {
  const std::uint8_t seed[16] = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
                                 0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f};
  constexpr std::size_t kWords = 64;
  std::uint64_t whole[kWords];
  std::uint64_t split[kWords];
  {
    Prg p(seed);
    p.fill(whole, kWords);
  }
  {
    Prg p(seed);
    p.fill(split, 32);
    p.fill(split + 32, 32);
  }
  CHECK(std::memcmp(whole, split, kWords * sizeof(std::uint64_t)) == 0);
}

// 不同种子输出不同。
void test_fill_different_seeds() {
  const std::uint8_t seed_a[16] = {0};
  const std::uint8_t seed_b[16] = {0};
  const_cast<std::uint8_t*>(seed_b)[0] = 0x01;  // 种子测试值（公开测试数据）
  constexpr std::size_t kWords = 16;
  std::uint64_t a[kWords];
  std::uint64_t b[kWords];
  Prg pa(seed_a);
  Prg pb(seed_b);
  pa.fill(a, kWords);
  pb.fill(b, kWords);
  CHECK(std::memcmp(a, b, kWords * sizeof(std::uint64_t)) != 0);
}

// ---- derive_child：不同 (domain,index) 流不重叠 ----

void test_derive_child_nonoverlap() {
  const std::uint8_t seed[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
  Prg parent(seed);
  constexpr std::size_t kWords = 8;  // 前 64 字节
  std::uint64_t s0[kWords];
  std::uint64_t s1[kWords];
  std::uint64_t s2[kWords];
  parent.derive_child(0, 0).fill(s0, kWords);
  parent.derive_child(0, 1).fill(s1, kWords);
  parent.derive_child(1, 0).fill(s2, kWords);
  CHECK(std::memcmp(s0, s1, 64) != 0);  // 同 domain 不同 index
  CHECK(std::memcmp(s0, s2, 64) != 0);  // 不同 domain
  CHECK(std::memcmp(s1, s2, 64) != 0);
}

// ---- NEON vs ref 对拍（aarch64）----

void test_neon_vs_ref() {
#if defined(SCL_TEST_HAVE_NEON)
  // 对拍种子/计数器是公开测试数据（非秘密）。
  const std::uint8_t key[16] = {0x60, 0x3d, 0xeb, 0x10, 0x15, 0xca, 0x71, 0xbe,
                               0x2b, 0x73, 0xae, 0xf0, 0x85, 0x7d, 0x77, 0x81};
  const std::uint8_t counter[16] = {0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
                                     0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff};
  Aes128RoundKeys rk = Aes128RoundKeys::expand(key);

  // 单块对拍（FIPS-197 C.1 向量另测；此处任意明文逐块对拍）。
  const std::uint8_t plain[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                   0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
  std::uint8_t out_ref[16];
  std::uint8_t out_neon[16];
  aes128_encrypt_block_ref(rk, plain, out_ref);
  aes128_encrypt_block_neon(rk, plain, out_neon);
  CHECK(bytes_equal(out_ref, out_neon, 16));

  // 多块 CTR 对拍（32 块 = 512 字节；同一密钥/计数器，输出必须 bit 一致）。
  constexpr std::uint64_t kBlocks = 32;
  static std::uint8_t buf_ref[kBlocks * 16];
  static std::uint8_t buf_neon[kBlocks * 16];
  std::memset(buf_ref, 0, sizeof(buf_ref));
  std::memset(buf_neon, 0, sizeof(buf_neon));
  aes128_ctr_xor_ref(rk, counter, kBlocks, buf_ref);
  aes128_ctr_xor_neon(rk, counter, kBlocks, buf_neon);
  CHECK(bytes_equal(buf_ref, buf_neon, sizeof(buf_ref)));

  // 运行时分发确认：aarch64 上 select_ctr_backend() 选 NEON。
  CHECK(select_ctr_backend() == aes128_ctr_xor_neon);
#else
  // x86：NEON 后端不编译（aes_neon.cpp 为空 TU），对拍跳过——报告注明。
  std::printf("prg_test: NEON 后端在本平台不编译，对拍跳过（x86 用参考实现/AES-NI）\n");
#endif
}

// ---- AES-NI vs ref 对拍（x86_64 + __AES__）----

void test_avx2_vs_ref() {
#if defined(SCL_TEST_HAVE_AVX2)
  // 对拍种子/计数器是公开测试数据（非秘密）。
  const std::uint8_t key[16] = {0x60, 0x3d, 0xeb, 0x10, 0x15, 0xca, 0x71, 0xbe,
                                0x2b, 0x73, 0xae, 0xf0, 0x85, 0x7d, 0x77, 0x81};
  const std::uint8_t counter[16] = {0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
                                    0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff};
  Aes128RoundKeys rk = Aes128RoundKeys::expand(key);

  // 单块对拍（任意明文逐块对拍，与 test_neon_vs_ref 相同数据）。
  const std::uint8_t plain[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                  0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
  std::uint8_t out_ref[16];
  std::uint8_t out_avx2[16];
  aes128_encrypt_block_ref(rk, plain, out_ref);
  aes128_encrypt_block_avx2(rk, plain, out_avx2);
  CHECK(bytes_equal(out_ref, out_avx2, 16));

  // NIST KAT 交叉验证：AES-NI 单块也过 FIPS-197 C.1 向量。
  {
    const std::uint8_t c1_key[16] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                                     0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};
    const std::uint8_t c1_plain[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                       0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
    const std::uint8_t c1_expect[16] = {0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
                                        0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a};
    Aes128RoundKeys rk_c1 = Aes128RoundKeys::expand(c1_key);
    std::uint8_t out[16];
    aes128_encrypt_block_avx2(rk_c1, c1_plain, out);
    CHECK(bytes_equal(out, c1_expect, 16));
  }

  // 多块 CTR 对拍（32 块 = 512 字节；同一密钥/计数器，输出必须 bit 一致）。
  constexpr std::uint64_t kBlocks = 32;
  static std::uint8_t buf_ref[kBlocks * 16];
  static std::uint8_t buf_avx2[kBlocks * 16];
  std::memset(buf_ref, 0, sizeof(buf_ref));
  std::memset(buf_avx2, 0, sizeof(buf_avx2));
  aes128_ctr_xor_ref(rk, counter, kBlocks, buf_ref);
  aes128_ctr_xor_avx2(rk, counter, kBlocks, buf_avx2);
  CHECK(bytes_equal(buf_ref, buf_avx2, sizeof(buf_ref)));

  // 运行时分发确认：x86_64 + AES-NI 上两个分发点都选 AES-NI。
  CHECK(select_ctr_backend() == aes128_ctr_xor_avx2);
  CHECK(select_block_backend() == aes128_encrypt_block_avx2);
#else
  // 非 x86_64 AES-NI（aarch64 或无 __AES__ 工具链）：AES-NI 后端不编译，
  // 对拍跳过（aarch64 由 NEON 对拍承担；x86 无 AES-NI 工具链回落参考实现）。
  std::printf("prg_test: AES-NI 后端在本平台不编译，对拍跳过（NEON/ref 承担）\n");
#endif
}

// ---- SecureBuffer 种子析构/move 后清零断言 ----

void test_secure_buffer_wipe() {
  // 析构清零不可直接观察（内存已释放）——以 move 后源清零为可观察断言；
  // 析构路径与 move 路径共用 wipe()（utils/secure_wipe.h），move 覆盖即
  // 覆盖 wipe 语义。
  sharea::SecureBuffer<std::uint8_t, 16> a;
  a.resize(16);
  for (std::size_t i = 0; i < 16; ++i) {
    a[i] = static_cast<std::uint8_t>(i);
  }
  sharea::SecureBuffer<std::uint8_t, 16> b(std::move(a));
  // move 后源已清零：size 0 且全字节零。
  CHECK(a.size() == 0);
  bool all_zero = true;
  for (std::size_t i = 0; i < b.capacity(); ++i) {
    all_zero = all_zero && (a.data()[i] == 0);
  }
  CHECK(all_zero);
  // 目标内容完整转移。
  bool moved_ok = true;
  for (std::size_t i = 0; i < 16; ++i) {
    moved_ok = moved_ok && (b[i] == static_cast<std::uint8_t>(i));
  }
  CHECK(moved_ok);

  // seed_from_os 产物经 SecureBuffer move 后同样清零（种子是秘密，§4.2）。
  auto seed = seed_from_os();
  CHECK(seed.size() == 16);
  sharea::SecureBuffer<std::uint8_t, 16> seed_moved(std::move(seed));
  CHECK(seed.size() == 0);
  all_zero = true;
  for (std::size_t i = 0; i < seed_moved.capacity(); ++i) {
    all_zero = all_zero && (seed.data()[i] == 0);
  }
  CHECK(all_zero);
}

// 生产构造（seed_from_os 路径）可产流（烟雾）。
void test_prg_os_seed_smoke() {
  Prg p;
  std::uint64_t out[4];
  p.fill(out, 4);
  // 输出不应全零（全零概率 2^-256；卡方粗检属 pbt 层，此处烟雾级）。
  bool all_zero = true;
  for (std::uint64_t v : out) {
    all_zero = all_zero && (v == 0);
  }
  CHECK(!all_zero);
}

}  // namespace

int main() {
  test_aes128_fips197_c1();
  test_ctr_sp800_38a_f51_block1();
  test_ctr_sp800_38a_f51_block2();
  test_ctr_sp800_38a_f51_consecutive();
  test_fill_replay();
  test_fill_continuation();
  test_fill_different_seeds();
  test_derive_child_nonoverlap();
  test_neon_vs_ref();
  test_avx2_vs_ref();
  test_secure_buffer_wipe();
  test_prg_os_seed_smoke();

  if (g_failures > 0) {
    std::fprintf(stderr, "prg_test: %d 项断言失败\n", g_failures);
    return 1;
  }
  std::printf("prg_test: PASS（NIST KAT + 重放/续流/异种子 + derive_child 隔离 + "
              "NEON/AES-NI 对拍 + SecureBuffer 擦除）\n");
  return 0;
}
