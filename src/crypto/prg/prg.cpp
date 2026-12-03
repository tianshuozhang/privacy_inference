// crypto/prg/prg.cpp —— AES-CTR PRG 实现（development-plan.md §6.1-3）
//
// 后端分发（coding-standard §7.2）：构造时一次决策（select_ctr_backend），
// fill 走函数指针，循环内无平台判断。
#include "crypto/prg/prg.h"

#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cassert>
#include <cerrno>
#include <cstdlib>

#include "crypto/prg/aes_ref.h"

#if defined(__aarch64__)
#include "crypto/prg/aes_neon_impl.h"
#endif

// x86_64 AES-NI 后端（债务批次 2：x86 补全）。__AES__ 是 GCC/Clang -maes 的
// 标记（NCS aarch64 与无 AES-NI 的 x86 编译均不定义——本 include 及 aes_avx2.cpp
// 内部实现整体不激活，aarch64 零影响）。
#if defined(__x86_64__) && defined(__AES__)
#include "crypto/prg/aes_avx2_impl.h"
#define SCL_PRG_HAVE_X86_AESNI 1
#endif

namespace sharea::crypto::prg {

namespace {

// 大端计数器 + n 块（128-bit 大端加法；n 是公开块计数）。
// SCL_WRAPAROUND: CTR 计数器空间 128-bit，环绕是有意语义（环绕即流重复，
// 单实例生成量远小于 2^128，由调用规模保证）。
void add_blocks_to_counter(const std::uint8_t in[kAesBlockSize], std::uint64_t n,
                            std::uint8_t out[kAesBlockSize]) noexcept {
  // 64-bit 大端段加：低 64 位 + n（n 公开），进位进高 64 位。
  std::uint64_t hi = 0;
  std::uint64_t lo = 0;
  for (int i = 0; i < 8; ++i) {
    hi = (hi << 8) | in[i];
    lo = (lo << 8) | in[8 + i];
  }
  // SCL_WRAPAROUND: 128-bit 计数器加法有意环绕。
  const std::uint64_t sum = lo + n;
  const std::uint64_t carry = (sum < lo) ? 1u : 0u;  // SCL_CT_PUB: 公开值
  hi += carry;                                       // SCL_WRAPAROUND
  for (int i = 0; i < 8; ++i) {
    out[i] = static_cast<std::uint8_t>(hi >> (56 - 8 * i));
    out[8 + i] = static_cast<std::uint8_t>(sum >> (56 - 8 * i));
  }
}

// 初始计数器全零。
SecureBuffer<std::uint8_t, kAesBlockSize> zero_counter() noexcept {
  SecureBuffer<std::uint8_t, kAesBlockSize> c;
  c.resize(kAesBlockSize);
  return c;  // raw_{} 零初始化 + resize：16 字节全零
}

}  // namespace

#if defined(__aarch64__)
// NEON 后端可用（aarch64 上 CE 必有，编译目标宏直接启用；x86 上该文件
// 的实现不编译——aes_neon.cpp 为空 TU，本处回落参考实现）。
CtrXorFn select_ctr_backend() noexcept { return aes128_ctr_xor_neon; }
#elif defined(SCL_PRG_HAVE_X86_AESNI)
// x86_64 + AES-NI：AES-NI 后端（债务批次 2 x86 补全；正确性经 prg_test
// NIST KAT 由 CI x86 门验证——本地 NCS aarch64 无法跑，见 aes_avx2_impl.h）。
CtrXorFn select_ctr_backend() noexcept { return aes128_ctr_xor_avx2; }
#else
// 非 aarch64 且 x86 无 AES-NI：参考实现。
CtrXorFn select_ctr_backend() noexcept { return aes128_ctr_xor_ref; }
#endif

SecureBuffer<std::uint8_t, kAes128KeySize> seed_from_os() noexcept {
  SecureBuffer<std::uint8_t, kAes128KeySize> seed;
  seed.resize(kAes128KeySize);

#if defined(__linux__)
  // Linux 系统调用熵源优先（coding-standard §4.3 唯一封装点；getrandom 系统调用，
  // Linux 3.17+）。glibc < 2.25 无 libc 包装（NCS gcc 10.3/glibc 2.28 有——
  // 但 -std=c++20 严格模式下 sys/random.h 声明可见性不可靠），统一走
  // syscall(SYS_getrandom) 形式（aarch64 上 SYS_getrandom 可用）。
  std::size_t got = 0;
  while (got < kAes128KeySize) {
    // SCL_CT_PUB: 已读字节数是公开循环计数（非秘密数据）。
    const long n = ::syscall(SYS_getrandom, seed.data() + got, kAes128KeySize - got, 0);
    if (n < 0) {
      if (errno == EINTR) {
        continue;  // SCL_CT_PUB: 信号中断重试（公开错误路径）
      }
      // 熵源不可用：环境错误，无合法值可返回（返回弱种子比停机更危险）。
      std::abort();
    }
    got += static_cast<std::size_t>(n);
  }
#else
  // /dev/urandom 兜底（非 Linux 平台）。
  const int fd = ::open("/dev/urandom", O_RDONLY);
  if (fd < 0) {
    std::abort();
  }
  std::size_t got = 0;
  while (got < kAes128KeySize) {
    const ssize_t n = ::read(fd, seed.data() + got, kAes128KeySize - got);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      ::close(fd);
      std::abort();
    }
    got += static_cast<std::size_t>(n);
  }
  ::close(fd);
#endif

  return seed;
}

Prg::Prg() noexcept : Prg(seed_from_os(), zero_counter(), select_ctr_backend()) {}

Prg::Prg(const std::uint8_t seed[kAes128KeySize]) noexcept
    : Prg(SecureBuffer<std::uint8_t, kAes128KeySize>{}, zero_counter(),
          select_ctr_backend()) {
  // 显式种子（测试复现路径）：委托构造以空种子展开轮密钥（全零密钥的展开，
  // 立即被下方重展开覆盖；不产生输出，无泄露面——注释说明而非掩盖）。
  m_seed.resize(kAes128KeySize);
  for (std::size_t i = 0; i < kAes128KeySize; ++i) {
    m_seed[i] = seed[i];
  }
  m_rk = Aes128RoundKeys::expand(m_seed.data());
}

Prg::Prg(SecureBuffer<std::uint8_t, kAes128KeySize>&& seed,
         SecureBuffer<std::uint8_t, kAesBlockSize>&& counter, CtrXorFn ctr) noexcept
    : m_seed(std::move(seed)),
      m_rk(Aes128RoundKeys::expand(m_seed.data())),
      m_counter(std::move(counter)),
      m_ctr(ctr) {
  // 计数器统一为 16 字节（zero_counter/derive_child 已填充；防御性 resize）。
  m_counter.resize(kAesBlockSize);
}

void Prg::fill(std::uint64_t* out, std::size_t n_words) noexcept {
  assert(out != nullptr && "Prg::fill out is null");
  if (n_words == 0) {
    return;  // 合法空操作
  }

  auto* out_bytes = reinterpret_cast<std::uint8_t*>(out);
  const std::size_t full_bytes = n_words * sizeof(std::uint64_t);  // 8n 字节
  const std::size_t n_full_blocks = full_bytes / kAesBlockSize;
  const bool has_tail = (full_bytes % kAesBlockSize) != 0;

  // 本轮起始计数器 = 初始计数器 + 已用块数（m_blocks_used 公开值）。
  std::uint8_t cur[kAesBlockSize];
  add_blocks_to_counter(m_counter.data(), m_blocks_used, cur);

  // 全块部分：out 对应字节先清零，CTR XOR 后即纯密钥流（后端语义 =
  // io ^ stream；调用方约定 out 为输出专用缓冲）。
  for (std::size_t i = 0; i < n_full_blocks * kAesBlockSize; ++i) {
    out_bytes[i] = 0;
  }
  if (n_full_blocks > 0) {
    m_ctr(m_rk, cur, static_cast<std::uint64_t>(n_full_blocks), out_bytes);
  }

  // 尾块（不足 16 字节）：栈上整块生成，只拷贝前导字节（不越界写 out）。
  if (has_tail) {
    std::uint8_t tail_ctr[kAesBlockSize];
    add_blocks_to_counter(cur, n_full_blocks, tail_ctr);
    std::uint8_t tail[kAesBlockSize] = {0};
    m_ctr(m_rk, tail_ctr, 1, tail);
    const std::size_t tail_off = n_full_blocks * kAesBlockSize;
    const std::size_t tail_len = full_bytes - tail_off;
    for (std::size_t i = 0; i < tail_len; ++i) {
      out_bytes[tail_off + i] = tail[i];
    }
    secure_zero(tail, sizeof(tail));
    secure_zero(tail_ctr, sizeof(tail_ctr));
  }

  // 推进续流位置（SCL_WRAPAROUND：环绕即流重复，2^128 周期由规模保证）。
  m_blocks_used += static_cast<std::uint64_t>(n_full_blocks) + (has_tail ? 1 : 0);

  secure_zero(cur, sizeof(cur));
}

Prg Prg::derive_child(std::uint32_t domain, std::uint64_t index) const noexcept {
  // 子实例：同种子，计数器域分片（domain | 0 | index 大端布局）。
  SecureBuffer<std::uint8_t, kAes128KeySize> child_seed;
  child_seed.resize(kAes128KeySize);
  for (std::size_t i = 0; i < kAes128KeySize; ++i) {
    child_seed[i] = m_seed[i];
  }
  SecureBuffer<std::uint8_t, kAesBlockSize> child_counter;
  child_counter.resize(kAesBlockSize);
  // [0..3]=domain、[4..7]=0、[8..15]=index（大端）：不同 (domain,index)
  // 初始计数器不同 → 前 2^64 块内流不重叠（index 平移隔离）。
  child_counter[0] = static_cast<std::uint8_t>(domain >> 24);
  child_counter[1] = static_cast<std::uint8_t>(domain >> 16);
  child_counter[2] = static_cast<std::uint8_t>(domain >> 8);
  child_counter[3] = static_cast<std::uint8_t>(domain);
  child_counter[4] = 0;
  child_counter[5] = 0;
  child_counter[6] = 0;
  child_counter[7] = 0;
  child_counter[8] = static_cast<std::uint8_t>(index >> 56);
  child_counter[9] = static_cast<std::uint8_t>(index >> 48);
  child_counter[10] = static_cast<std::uint8_t>(index >> 40);
  child_counter[11] = static_cast<std::uint8_t>(index >> 32);
  child_counter[12] = static_cast<std::uint8_t>(index >> 24);
  child_counter[13] = static_cast<std::uint8_t>(index >> 16);
  child_counter[14] = static_cast<std::uint8_t>(index >> 8);
  child_counter[15] = static_cast<std::uint8_t>(index);
  return Prg(std::move(child_seed), std::move(child_counter), m_ctr);
}

}  // namespace sharea::crypto::prg
