// crypto/prg/aes_neon_impl.h —— NEON 后端内部接口（aarch64 专用）
//
// 仅被 prg.cpp 在 __aarch64__ 下 include（编译目标宏直接启用——aarch64 上
// ARM Cryptography Extensions 必有，coding-standard §7.2；x86 上本头不编译）。
// 对拍入口 aes128_encrypt_block_neon 暴露给 tests/prg_test.cc 做 ref vs NEON
// 逐块对拍（同一密钥/计数器输出必须 bit 一致）。
#ifndef SHAREA_CRYPTO_PRG_AES_NEON_IMPL_H_
#define SHAREA_CRYPTO_PRG_AES_NEON_IMPL_H_

#include <cstdint>

#include "crypto/prg/aes_ref.h"  // SCL_CT_ANNOTATE 宏与 AES 常量

namespace sharea::crypto::prg {

/// SCL_CT: AES-128 单块加密（ARM Cryptography Extensions：vaeseq_u8/vaesmcq_u8）。
/// CT 完整验证对象（ct-grind/dudect 用例针对本路径；docs/ct-inventory.md 已登记）。
/// 审查要求：无秘密相关分支/内存索引（AES 轮函数由 CE 指令完成，无查表）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
void aes128_encrypt_block_neon(const Aes128RoundKeys& rk,
                               const std::uint8_t in[kAesBlockSize],
                               std::uint8_t out[kAesBlockSize]) noexcept;

/// SCL_CT: AES-128 多块 CTR 加密（NEON 后端）。与 ref 版逐块 bit 一致（对拍）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
void aes128_ctr_xor_neon(const Aes128RoundKeys& rk, const std::uint8_t counter[kAesBlockSize],
                         std::uint64_t n_blocks, std::uint8_t* io) noexcept;

}  // namespace sharea::crypto::prg

#endif  // SHAREA_CRYPTO_PRG_AES_NEON_IMPL_H_
