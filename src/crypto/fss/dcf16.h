// crypto/fss/dcf16.h —— 16-bit DCF（全遍历测试专用；development-plan.md §6.1-6）
//
// 与 dcf.h 同构造的 16-bit 域版本（任务书 B-3：MP-SPDZ 交叉对拍降级为
// 16-bit 全遍历 65536 点验证核心属性——全遍历是比随机抽样更强的对拍口径）。
// 构造/布局/CT 注记与 dcf.h 完全一致（kDcf16Bits = 16 层）；实现见 dcf16.cpp。
#ifndef SHAREA_CRYPTO_FSS_DCF16_H_
#define SHAREA_CRYPTO_FSS_DCF16_H_

#include <cstddef>
#include <cstdint>

#include "crypto/fss/dcf.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::fss {

inline constexpr std::size_t kDcf16Bits = 16;
inline constexpr std::size_t kDcf16LayerWords = kDcfLayerWords;

// 16-bit key 字数：party + seed(2) + t_init + 16 层×7 + 输出随机化。
inline constexpr std::size_t dcf16_key_words() noexcept {
  return 4 + kDcf16Bits * kDcf16LayerWords + 1;
}

// 布局与 DcfKey 相同语义（复用 DcfKey 类型：words() 长度区分 16/64-bit）。
using Dcf16Key = DcfKey;

[[nodiscard]] Status dcf16_gen(std::uint16_t alpha, std::uint64_t delta,
                               sharea::crypto::prg::Prg& prg, Dcf16Key* key0,
                               Dcf16Key* key1);

/// SCL_CT: DCF16 Eval（16-bit 域；coding-standard §4.1：fss eval 全系 CT）。
/// 与 dcf_eval 同 CT 语义（方向选择全掩码算术）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
std::uint64_t dcf16_eval(const Dcf16Key& key, std::uint16_t x) noexcept;

}  // namespace sharea::crypto::fss

#endif  // SHAREA_CRYPTO_FSS_DCF16_H_
