// share/deterministic_truncation.cpp —— 确定性截断实现（edBits 路线，§6.3-6）
//
// 路线、正确性/安全性注记见 deterministic_truncation.h 头注。
#include "share/deterministic_truncation.h"

#include <cstdint>
#include <utility>

#include "share/boolean.h"
#include "share/convert.h"

namespace sharea::share {

Result<AdditiveShare<Z64, Plain>> deterministic_trunc_share(
    const AdditiveShare<Z64, Plain>& in, unsigned s, Party& party,
    MaterialPool& pool) {
  if (s > 63) {
    // 公开参数校验（s 是公开值，错误信息含 s 数字不违规 §4.8）。
    // s=64 无意义（截断全部位），s > 64 同 trunc_share 上限。
    return Result<AdditiveShare<Z64, Plain>>::err(
        {SclErrorCode::kInvalidArgument,
         "deterministic_trunc_share: s must be in [0, 63]"});
  }
  const std::size_t n = in.size();
  if (n == 0) {
    return Result<AdditiveShare<Z64, Plain>>::ok(AdditiveShare<Z64, Plain>{});
  }

  // 1) A2B：提取 x 的全部 64 位（n*64 Boolean 份额）。
  SCL_TRY(auto bits, a2b(in, party, pool));

  // 2) 算术右移 s 位（本地操作，零通信）。
  //    布局：bits[idx], idx = elem*64 + k（k=0 LSB ... k=63 MSB）。
  //    算术右移语义（补码有符号 floor(x_signed/2^s)，= arith_shift_public）：
  //      结果位 j = x_{j+s}  （j ∈ [0, 64-s)，源位 j+s）
  //      结果位 j = x_63      （j ∈ [64-s, 64)，符号扩展——MSB 复制 s 份）
  //    本地份额重排：两方各自对自己的 Boolean 份额做同样的位搬运（份额值 ∈ {0,1}，
  //      搬运保持 XOR 和语义——双方同位置份额的 XOR = 搬运后的秘密位值）。
  //    SCL_CT_PUB：位索引 j/k/s 公开；无秘密参与分支。
  SecretVec shifted_bits(bits.size());
  const std::uint64_t* bits_data = bits.data();
  for (std::size_t elem = 0; elem < n; ++elem) {
    const std::size_t base = elem * 64;
    for (unsigned j = 0; j < 64; ++j) {
      std::uint64_t src_bit;
      if (j < 64 - s) {
        // 源位 j+s：右移 s 位（高位移到低位）。
        src_bit = bits_data[base + j + s] & 1ull;
      } else {
        // 符号扩展：高 s 位补 MSB（x_63）。
        src_bit = bits_data[base + 63] & 1ull;
      }
      shifted_bits[base + j] = src_bit;
    }
  }
  BooleanSharePlain shifted_sh(std::move(shifted_bits));

  // 3) B2A：右移后的 64 位重组为加法份额 = floor(x_signed / 2^s)（算术右移）。
  // 第二次 Result 解包不走 SCL_TRY（宏展开的 scl_try_result_ 与上方 a2b 同名，
  // -Wshadow 报错——同 truncation.cpp 模式手动解包）。
  Result<AdditiveShare<Z64, Plain>> b2a_result = b2a(shifted_sh, party, pool);
  if (b2a_result.is_err()) {
    return Result<AdditiveShare<Z64, Plain>>::err(b2a_result.error());
  }
  AdditiveShare<Z64, Plain> out = std::move(b2a_result.value());

  return Result<AdditiveShare<Z64, Plain>>::ok(std::move(out));
}

}  // namespace sharea::share
