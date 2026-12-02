// crypto/prg/aes_ref.h —— AES-128 参考实现（development-plan.md §2.3、§6.1-3；
// coding-standard.md §P6 参考实现先行、§7.2 三层后端的第一层）
//
// 定位：
// - 纯 C++ 可移植实现（标准 S-box 查表，无平台 intrinsic），作为**正确性
//   oracle 永久保留**（coding-standard §P6：SIMD 后端逐个对拍本实现）；
// - 本实现不是性能路径：性能路径是 NEON/AVX2 后端（运行时分发，§7.2）。
//
// CT 说明（coding-standard §4.1）：
// - PRG 全部函数按规范要求标注 SCL_CT；
// - **参考实现优先正确性**：S-box 查表以密钥派生索引寻址（T-table 类缓存
//   侧信道面），本实现的 CT **未做硬件级验证**（ct-grind/dudect 针对性
//   验证由 NEON 后端承担）；已在 docs/ct-inventory.md 登记时注明。
//
// 依赖方向（development-plan.md §5.1）：仅 utils 头（SecureBuffer 秘密存储），
// 不依赖 registry 之外任何上层模块。
#ifndef SHAREA_CRYPTO_PRG_AES_REF_H_
#define SHAREA_CRYPTO_PRG_AES_REF_H_

#include <cstddef>
#include <cstdint>

#include "utils/secure_wipe.h"

// SCL_CT_ANNOTATE：clang 下展开为 CT annotate 属性（供 ct-grind/dudect 按
// 符号定位）；GCC 下为空（GCC 不识别 clang 命名属性，-Werror=attributes
// 下报错）。属性字面文本以注释形式与 SCL_CT 文档标签在各函数声明上成对
// 出现（tools/check-ct-tags.sh 按文本配对检查）。
#if defined(__clang__)
#define SCL_CT_ANNOTATE_IMPL(n) [[clang::annotate(n)]]
#define SCL_CT_ANNOTATE SCL_CT_ANNOTATE_IMPL("scl-constant-time")
#else
#define SCL_CT_ANNOTATE
#endif

namespace sharea::crypto::prg {

// AES-128 轮数（FIPS-197 §5）。
inline constexpr std::size_t kAes128Rounds = 10;
// AES 块大小（字节）。
inline constexpr std::size_t kAesBlockSize = 16;
// AES-128 密钥大小（字节）。
inline constexpr std::size_t kAes128KeySize = 16;

// AES-128 密钥扩展后的轮密钥（11 个 16 字节轮密钥，FIPS-197 §5.2）。
//
// 轮密钥是秘密数据（等价于密钥）：存储一律 SecureBuffer（coding-standard §4.2），
// 析构/move 后自动擦除。
class Aes128RoundKeys {
public:
  // 从 16 字节主密钥展开轮密钥（FIPS-197 §5.2 key expansion）。
  // key 必须指向 16 字节；展开结果为 44 个 32-bit 字。
  static Aes128RoundKeys expand(const std::uint8_t* key) noexcept;

  // 不可默认构造（轮密钥必须经 expand 产生，防未初始化使用）。
  Aes128RoundKeys() = delete;
  ~Aes128RoundKeys() = default;
  Aes128RoundKeys(const Aes128RoundKeys&) = delete;
  Aes128RoundKeys& operator=(const Aes128RoundKeys&) = delete;
  Aes128RoundKeys(Aes128RoundKeys&&) noexcept = default;
  Aes128RoundKeys& operator=(Aes128RoundKeys&&) noexcept = default;

  // 轮密钥字访问（round 0..10，word 0..3；FIPS-197 w[i] = w[4*round+word]）。
  std::uint32_t word(std::size_t round, std::size_t w) const noexcept {
    return m_w[round * 4 + w];
  }

  // 原始 44 字视图（后端实现按字消费）。
  const std::uint32_t* words() const noexcept { return m_w.data(); }

private:
  // 仅 expand（本类静态成员）可构造：轮密钥必须经 key expansion 产生。
  explicit Aes128RoundKeys(SecureBuffer<std::uint32_t, 44>&& w) noexcept
      : m_w(std::move(w)) {}

  SecureBuffer<std::uint32_t, 44> m_w;
};

/// SCL_CT: AES-128 单块加密（FIPS-197 §5.3 等价逆 Cipher 路径的正向实现）。
/// 参考实现：CT 未做硬件级验证（S-box 查表按密钥派生状态索引寻址），
/// ct-grind/dudect 验证由 NEON 后端承担；本实现作为正确性 oracle 保留
/// （coding-standard §P6/§4.1，docs/ct-inventory.md 已注明）。
/// 审查要求：无秘密相关分支；查表索引是秘密派生状态（已知残余面，如实登记）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
void aes128_encrypt_block_ref(const Aes128RoundKeys& rk, const std::uint8_t in[kAesBlockSize],
                              std::uint8_t out[kAesBlockSize]) noexcept;

/// SCL_CT: AES-128 多块 CTR 加密（参考实现后端的底层）。
/// 与 aes128_encrypt_block_ref 同 CT 语义（逐块调用单块路径）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
void aes128_ctr_xor_ref(const Aes128RoundKeys& rk, const std::uint8_t counter[kAesBlockSize],
                        std::uint64_t n_blocks, std::uint8_t* io) noexcept;

// ---- 单块 AES 加密运行时分发（§7.2：构造时一次决策）----
// DCF 等逐块 AES 消费方经此分发选 NEON（aarch64）或 ref（x86）后端，
// 而非硬编码 _ref 调用——DCF eval 性能债修复（M2-6.3-9）核心入口。
using AesBlockFn = void (*)(const Aes128RoundKeys& rk, const std::uint8_t in[kAesBlockSize],
                            std::uint8_t out[kAesBlockSize]) noexcept;

// 运行时选定的单块后端（aarch64 → NEON CE；否则 → ref）。
AesBlockFn select_block_backend() noexcept;

}  // namespace sharea::crypto::prg

#endif  // SHAREA_CRYPTO_PRG_AES_REF_H_
