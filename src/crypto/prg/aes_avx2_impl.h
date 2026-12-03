// crypto/prg/aes_avx2_impl.h —— AES-128 AVX2/AES-NI 后端内部接口（x86_64 专用）
//
// 仅在 x86_64 且编译期 AES-NI 可用（GCC/Clang -maes 标记宏 __AES__——由
// CMake check_cxx_source_compiles 探测后对 aes_avx2.cpp 与测试 TU 传递）时
// 被 include 并编译（coding-standard §7.2）；aarch64 上本头不编译（NEON
// 后端由 aes_neon_impl.h 承担）；x86 无 AES-NI 的工具链上不编译（回落
// 参考实现）。
//
// ============ 正确性验证策略（如实声明）============
// 开发与权威验证环境（NCS）是 aarch64——AVX2/AES-NI 路径**无法在本地跑**。
// 正确性依赖以下两层既有测试（x86 上自动覆盖 AVX2 路径，测试无需改动）：
// 1. NIST KAT（tests/prg_test.cc）：x86 上 select_block_backend()/
//    select_ctr_backend() 分发到 AES-NI 后端后，FIPS-197 C.1 与
//    SP 800-38A F.5.1 KAT 向量即自动验证本实现（分发点换后端，KAT 不变）；
// 2. GitHub Actions x86 CI（.github/workflows/ci.yml ubuntu runner）：
//    每次 push/PR 跑全量 ctest——AVX2 后端的正确性门。
// aarch64 构建零影响：本文件全 __x86_64__ 门控，aes_avx2.cpp 在非 x86
// 编译为空 TU。
#ifndef SHAREA_CRYPTO_PRG_AES_AVX2_IMPL_H_
#define SHAREA_CRYPTO_PRG_AES_AVX2_IMPL_H_

#if defined(__x86_64__) && defined(__AES__)

#include <cstdint>

#include "crypto/prg/aes_ref.h"  // SCL_CT_ANNOTATE 宏与 AES 常量

namespace sharea::crypto::prg {

/// SCL_CT: AES-128 单块加密（x86 AES-NI：_mm_aesenc_si128/_mm_aesenclast_si128）。
/// CT 验证对象（无查表——AES 轮函数由 AES-NI 指令完成；ct-grind/dudect
/// 用例由 CI x86 门承担——本地 NCS aarch64 无法跑本路径，如实声明）。
/// 审查要求：无秘密相关分支/内存索引（轮函数由指令完成，无查表）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
void aes128_encrypt_block_avx2(const Aes128RoundKeys& rk,
                               const std::uint8_t in[kAesBlockSize],
                               std::uint8_t out[kAesBlockSize]) noexcept;

/// SCL_CT: AES-128 多块 CTR 加密（AES-NI 后端）。与 ref 版逐块 bit 一致
/// （对拍：tests/prg_test.cc 的 NIST SP 800-38A KAT 经分发自动覆盖）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
void aes128_ctr_xor_avx2(const Aes128RoundKeys& rk,
                         const std::uint8_t counter[kAesBlockSize],
                         std::uint64_t n_blocks, std::uint8_t* io) noexcept;

}  // namespace sharea::crypto::prg

#endif  // __x86_64__ && __AES__

#endif  // SHAREA_CRYPTO_PRG_AES_AVX2_IMPL_H_
