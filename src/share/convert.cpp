// share/convert.cpp —— edBits A↔B 转换实现（development-plan.md §6.3-6）
//
// 协议路线、物料契约、CT/安全性注记见 convert.h 头注。
#include "share/convert.h"

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "runtime/channel.h"
#include "share/arithmetic.h"
#include "share/boolean.h"

namespace sharea::share {

namespace {

// 序列化：uint64 数组 -> 字节 Buffer（小端平台字节序，与 truncation.cpp 同）。
Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

}  // namespace

MaterialTypeId dabit_material_type() {
  return register_material_type(kDaBitMaterialName);
}

// ---- A2B（edBits 逐位提取，批量 1 轮）----
Result<BooleanSharePlain> a2b(const AdditiveShare<Z64, Plain>& in,
                               Party& party, MaterialPool& pool) {
  const std::size_t n = in.size();
  if (n == 0) {
    return Result<BooleanSharePlain>::ok(BooleanSharePlain{});
  }
  const std::size_t n_bits = n * 64;

  // 1) daBit 物料：64 个/元素，共 n*64 个 daBit（data 长度 2*n_bits）。
  SCL_TRY(auto material, pool.acquire(dabit_material_type(), make_dabit_shape(n_bits)));
  // material.data 布局：[<b>_A(0), <b>_B(0), <b>_A(1), <b>_B(1), ...]（2*n_bits）。
  const std::uint64_t* dabit = material.data.data();
  if (material.data.size() != 2 * n_bits) {
    return Result<BooleanSharePlain>::err(
        {SclErrorCode::kMaterialShortage,
         "a2b: dabit material size mismatch (expected 2*n_bits)"});
  }

  // 2) 构造 c_i = <x>_elem - 2^k·<b>_A（逐 bit k ∈ [0,64)，逐元素 elem ∈ [0,n)）。
  //    布局：c_arr[idx] 其中 idx = elem*64 + k，daBit 索引同 idx。
  //    c = x_elem - 2^k·b_idx（模 2^64）；双方互发 c_i → c 公开。
  std::vector<std::uint64_t> c_local(n_bits);
  for (std::size_t elem = 0; elem < n; ++elem) {
    const std::uint64_t x_share = in[elem];  // <x>_本方
    for (unsigned k = 0; k < 64; ++k) {
      const std::size_t idx = elem * 64 + k;
      const std::uint64_t b_A = dabit[2 * idx] & 1ull;  // <b>_A LSB（b ∈ {0,1}，Z_{2^64} 份额的 LSB = Z_2 投影）
      // SCL_WRAPAROUND: 环减法（c_i = <x> - 2^k·<b>_A），有意环绕。
      const std::uint64_t pow2k = std::uint64_t(1) << k;
      c_local[idx] = x_share - pow2k * b_A;  // b_A ∈ {0,1}，2^k*b_A 只在第 k 位贡献
    }
  }

  // 3) 互发 c_i（在线 1 轮，批量 n_bits 元素）。
  IChannel& ch = party.channel();
  ch.send(to_bytes(c_local.data(), n_bits));
  Result<Buffer> peer_result = ch.recv();
  if (peer_result.is_err()) {
    return Result<BooleanSharePlain>::err(peer_result.error());
  }
  Buffer peer_buf = std::move(peer_result.value());
  if (peer_buf.size() != n_bits * sizeof(std::uint64_t)) {
    return Result<BooleanSharePlain>::err(
        {SclErrorCode::kChannelClosed, "a2b: peer frame size mismatch"});
  }

  // 4) c = c_0 + c_1 = x - 2^k·b（公开值；c_local 是本方份额，peer 是对端）。
  //    注：A2B 的 c 公开式是 c_0 + c_1（加法份额和），因 <x>_0 + <x>_1 = x，
  //    <b>_A0 + <b>_A1 = b，故 c = x - 2^k·b。
  std::vector<std::uint64_t> c_pub(n_bits);
  std::memcpy(c_pub.data(), peer_buf.data(), n_bits * sizeof(std::uint64_t));
  for (std::size_t idx = 0; idx < n_bits; ++idx) {
    // SCL_WRAPAROUND: 环加法（份额和），有意环绕。
    c_pub[idx] += c_local[idx];
  }

  // 5) <x_k>_B 布尔份额构造（edBits 正确性）。
  //    c 公开 = x - 2^k·b；c 的**第 k 位** = x_k ⊕ b（头注正确性推导）。
  //    注意：提取 c 的第 k 位，不是 LSB（c 的 LSB = x_0，非 x_k）。
  //    <b>_B0 ⊕ <b>_B1 = b；分配：P0：<x_k>_B0 = c_k ⊕ <b>_B0；P1：<x_k>_B1 = <b>_B1。
  //    XOR 和 = c_k ⊕ b = x_k。正确（只 P0 加 c_k）。
  //    分支于公开 party_id——SCL_CT_PUB（party_id 公开，非秘密分支）。
  SecretVec out_bits(n_bits);
  const bool is_p0 = (party.party_id() == 0);
  for (std::size_t elem = 0; elem < n; ++elem) {
    for (unsigned k = 0; k < 64; ++k) {
      const std::size_t idx = elem * 64 + k;
      const std::uint64_t c_bit = (c_pub[idx] >> k) & 1ull;  // 公开 c 的第 k 位
      const std::uint64_t b_B = dabit[2 * idx + 1] & 1ull;    // <b>_B 本方 LSB
      if (is_p0) {
        out_bits[idx] = c_bit ^ b_B;
      } else {
        out_bits[idx] = b_B;
      }
    }
  }
  return Result<BooleanSharePlain>::ok(BooleanSharePlain(std::move(out_bits)));
}

// ---- B2A（Boolean → Arithmetic，daBit-based 逐位转换）----
//
// Z_2 ⊂ Z_{2^64} 的零通信路径在多 bit 组装时错误：b0_k + b1_k ∈ {0,1,2}，
// 当 =2 时 2·2^k = 2^(k+1) 产生进位污染高位。正确 B2A 需要逐位转换。
//
// 协议（与 A2B 对称，批量 1 轮）：
// 对每个 bit k：daBit (b, <b>_A, <b>_B)。
//   P0 持 boolean share <x_k>_B0，P1 持 <x_k>_B1，XOR 和 = x_k。
//   构造 d_i = <x_k>_B_i ⊕ <b>_B_i（本地 XOR）；
//   双方互发 d_i → d = x_k ⊕ b（公开）；
//   <x_k>_A0 = d · <b>_A0（本地：d 是公开 bit，<b>_A0 是加法份额）；
//   <x_k>_A1 = d · <b>_A1 - d · b（P1 减去 d·b 修正项——但 P1 不知 b。
//   简化：P0 持 d·<b>_A0，P1 持 d·<b>_A1，和 = d·b。
//   x_k = d ⊕ b = d + b - 2·d·b（mod 2^64，当 d,b ∈ {0,1}）。
//   <x_k>_A0 = d·<b>_A0 + d·(0 if P0 else 0)——不，需要更仔细。
//
// 最简正确路径（semi-honest）：逐 bit 揭示 d=x_k⊕b（公开），然后
//   x_k = d ⊕ b = d + b - 2·(d & b)（mod 2^64）。
//   <b>_A0 + <b>_A1 = b（加法份额）。
//   <x_k>_A0 = d·<b>_A0（P0 本地）；
//   <x_k>_A1 = d·<b>_A1 + (d ⊕ 1)·b - b = ... 太复杂。
//
// 实用方案：B2A = 揭示 d=x_k⊕b 后，x_k = d ⊕ b。
//   两方各持 <b>_A（加法份额）。d 公开。
//   <x_k>_A0 = d·<b>_A0 + (d ? (0 - <b>_A0_excess) : 0)
//   简化：x_k = d ⊕ b = d + b - 2·d·b。
//   <x_k>_A0 = d·<b>_A0 + (1-d)·(0) ... still complex.
//
// 最清晰：x_k = d XOR b = d + b (mod 2)。在 Z_{2^64}：
//   x_k = d + b - 2·d·b = d + b·(1 - 2d) = d + b·(1 if d=0 else -1)。
//   <x_k>_A0 = d·0 + (1-d)·<b>_A0 + d·(0 - <b>_A0) = <b>_A0·(1-2d)
//   <x_k>_A1 = d + (1-d)·<b>_A1 + d·(0 - <b>_A1) = d + <b>_A1·(1-2d)
//   和 = d + (<b>_A0+<b>_A1)·(1-2d) = d + b·(1-2d) = d + b - 2db = d⊕b ✓
//   （d 公开 ∈{0,1}，(1-2d) ∈ {1, -1}）
Result<AdditiveShare<Z64, Plain>> b2a(const BooleanSharePlain& in,
                                       Party& party, MaterialPool& pool) {
  const std::size_t n_bits = in.size();
  if (n_bits == 0) {
    return Result<AdditiveShare<Z64, Plain>>::ok(AdditiveShare<Z64, Plain>{});
  }
  if (n_bits % 64 != 0) {
    return Result<AdditiveShare<Z64, Plain>>::err(
        {SclErrorCode::kInvalidArgument,
         "b2a: bit count must be multiple of 64"});
  }
  const std::size_t n = n_bits / 64;

  SCL_TRY(auto material, pool.acquire(dabit_material_type(), make_dabit_shape(n_bits)));
  const std::uint64_t* dabit = material.data.data();
  if (material.data.size() != 2 * n_bits) {
    return Result<AdditiveShare<Z64, Plain>>::err(
        {SclErrorCode::kMaterialShortage,
         "b2a: dabit material size mismatch"});
  }

  // d_i = <x_k>_B_i ⊕ <b>_B_i（本地 XOR，boolean share of x_k ⊕ b）
  std::vector<std::uint64_t> d_local(n_bits);
  for (std::size_t idx = 0; idx < n_bits; ++idx) {
    const std::uint64_t x_B = in[idx] & 1ull;        // <x_k>_B 本方 LSB
    const std::uint64_t b_B = dabit[2 * idx + 1] & 1ull;  // <b>_B 本方 LSB
    d_local[idx] = x_B ^ b_B;
  }

  // 互发 d_i（在线 1 轮）
  IChannel& ch = party.channel();
  ch.send(to_bytes(d_local.data(), n_bits));
  Result<Buffer> peer_result = ch.recv();
  if (peer_result.is_err()) {
    return Result<AdditiveShare<Z64, Plain>>::err(peer_result.error());
  }
  Buffer peer_buf = std::move(peer_result.value());
  if (peer_buf.size() != n_bits * sizeof(std::uint64_t)) {
    return Result<AdditiveShare<Z64, Plain>>::err(
        {SclErrorCode::kChannelClosed, "b2a: peer frame size mismatch"});
  }

  // d = d_0 ⊕ d_1 = x_k ⊕ b（公开）
  std::vector<std::uint64_t> d_pub(n_bits);
  std::memcpy(d_pub.data(), peer_buf.data(), n_bits * sizeof(std::uint64_t));
  for (std::size_t idx = 0; idx < n_bits; ++idx) {
    d_pub[idx] ^= d_local[idx];  // XOR 和（boolean 揭示）
    d_pub[idx] &= 1ull;  // 只取 LSB
  }

  // <x_k>_A_i = (1-2d)·<b>_A_i + (i==0 ? 0 : d)
  // P0: <x_k>_A0 = (1-2d)·<b>_A0
  // P1: <x_k>_A1 = d + (1-2d)·<b>_A1
  // 和 = d + (1-2d)·b = d ⊕ b = x_k ✓
  const bool is_p0 = (party.party_id() == 0);
  SecretVec out(n);
  for (std::size_t elem = 0; elem < n; ++elem) {
    std::uint64_t acc = is_p0 ? 0 : 0;  // P1 加 d·2^k 将在下面逐 bit 累加
    for (unsigned k = 0; k < 64; ++k) {
      const std::size_t idx = elem * 64 + k;
      const std::uint64_t d = d_pub[idx];           // 公开 ∈ {0,1}
      const std::uint64_t b_A = dabit[2 * idx] & 1ull;  // <b>_A LSB
      // factor = (1 - 2d) ∈ {1, -1}（mod 2^64）
      const std::uint64_t factor = 1ull - 2ull * d;  // d=0→1, d=1→-1
      // SCL_WRAPAROUND: 环乘/加法（有意环绕）
      std::uint64_t x_k_A = factor * b_A;            // (1-2d)·<b>_A
      if (!is_p0) {
        x_k_A += d;  // P1 加 d
      }
      // 权重组装：acc += x_k_A << k——但 x_k_A ∈ {0,1,-1}，
      // 需用环加法（不进位到高位 bit——因为 x_k_A 是 bit 语义，
      // 2^k·x_k_A 在 Z_{2^64} 下正确：x_k_A=1→2^k, x_k_A=-1→-2^k=2^64-2^k）
      acc += x_k_A << k;  // SCL_WRAPAROUND: 环加法（有意环绕）
    }
    out[elem] = acc;
  }
  return Result<AdditiveShare<Z64, Plain>>::ok(
      AdditiveShare<Z64, Plain>(std::move(out)));
}

}  // namespace sharea::share