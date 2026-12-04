// share/boolean.h —— Boolean 份额（bit-level，Z_{2} 加法份额；development-plan.md
// §5.4 目录条目、§2.2 "秘密分享与转换：Boolean（位级）、A↔B 转换 edBits/daBits"、
// §6.3-6 本任务）
//
// 职责宪章（§5.2）：份额类型代数（加、数乘、A↔B、截断）及其协议；随机性经
// MaterialPool；不做具体算子逻辑；不 include crypto 协议头。
//
// ============ 类型设计 ============
// BooleanShare = Z_{2} 上的加法份额（bit share）。
// - 环 tag Bit：Z_{2}（元素 uint64_t，只用 LSB；高 63 位为零——存储用 SecretVec
//   槽同型 uint64_t，与 AdditiveShare 同存储模型，便于 A↔B 转换载荷交互）；
// - 代数：XOR（Z_2 加法）、AND（Z_2 乘法——AND 需乘法三元组物料，本头只声明
//   代数原语；在线 AND 协议非本任务范围，triple.h 物料体系复用）；
// - 模板风格与 AdditiveShare 对齐（RingT + AuthLevel，AuthLevel=Plain 占位）。
//
// 与 AdditiveShare 的关系（§5.1-4）：share/ 内部允许依赖底层 share 类型
// （convert 依赖 arithmetic/boolean 定义，禁止反向）。BooleanShare 是 A↔B
// 转换的目标态：A2B 将一个 AdditiveShare<Z64>（n 个 64-bit 值）转为 n*64 个
// BooleanShare（每位一份）；B2A 逆转换。
//
// 存储注记：一个 BooleanShare 承载 n 个 bit 份额（n = 对应环元素数 ×64 或
// 独立 bit 向量长度）。位级份额以 uint64_t 槽承载（LSB 有效，高 63 位零——
// XOR/AND 运算在 uint64_t 上逐位进行但语义只取 LSB）。
#ifndef SHAREA_SHARE_BOOLEAN_H_
#define SHAREA_SHARE_BOOLEAN_H_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "share/arithmetic.h"  // RingTraits 主模板（<Bit> 特化的声明基——
                                // 自包含修复：此前靠调用方字母序先 include
                                // arithmetic.h 偶然成立）
#include "share/auth.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea {

// Z_{2} 环 tag（BooleanShare 的环——bit 域）。
struct Bit {};

// RingTraits<Bit>：Z_{2} 环属性。元素 uint64_t（存储槽同型，语义取 LSB）。
template <>
struct RingTraits<Bit> {
  using Element = std::uint64_t;
  static constexpr unsigned kBits = 1;
};

// RingT concept 对 Bit 的满足性经上方特化自动获得（Element = uint64_t，
// std::unsigned_integral 满足，kBits convertible to unsigned）。

// ---- Boolean 份额（Z_{2} 加法份额，development-plan.md §6.3-6）----
//
// - 底层存储 SecretVec（§4.2 强制：析构/deallocate 前自动清零）；
// - 语义：每槽一个 bit 份额（LSB 有效，高 63 位零——构造时由调用方保证；
//   XOR/AND 运算结果的高位由运算语义保证：XOR/AND 对 LSB 外的位也合法运算，
//   但语义只取 LSB，故调用方在组装回环元素时只取 LSB）；
// - XOR = Z_2 加法（本地份额对齐逐位异或）；AND = Z_2 乘法（需乘法三元组，
//   本头只声明在线 AND 接口，三元组物料经 MaterialPool——与 AdditiveShare 的
//   triple 体系同一抽象）。
template <AuthLevel A = Plain>
class BooleanShare {
public:
  using Element = typename RingTraits<Bit>::Element;

  BooleanShare() noexcept = default;

  explicit BooleanShare(SecretVec&& payload) noexcept : m_payload(std::move(payload)) {}

  BooleanShare(const BooleanShare&) = delete;
  BooleanShare& operator=(const BooleanShare&) = delete;
  BooleanShare(BooleanShare&&) noexcept = default;
  BooleanShare& operator=(BooleanShare&&) noexcept = default;
  ~BooleanShare() = default;

  std::size_t size() const noexcept { return m_payload.size(); }
  bool empty() const noexcept { return m_payload.empty(); }

  const Element* data() const noexcept { return m_payload.data(); }
  const Element& operator[](std::size_t i) const noexcept { return data()[i]; }

  // XOR（Z_2 加法，本地份额对齐）。LSB 语义：两 LSB 的 XOR 即 Z_2 和。
  // 高位：payload 槽高位若非零会经 XOR 保留语义（bitwise XOR），但 BooleanShare
  // 不变量约定高位零——调用方组装时只取 LSB（见 a2b/b2a 实现）。
  BooleanShare operator^(const BooleanShare& rhs) const& {
    BooleanShare out;
    out.m_payload.resize(m_payload.size());
    for (std::size_t i = 0; i < m_payload.size(); ++i) {
      out.m_payload[i] = m_payload[i] ^ rhs.m_payload[i];
    }
    return out;
  }

  BooleanShare& operator^=(const BooleanShare& rhs) & {
    for (std::size_t i = 0; i < m_payload.size(); ++i) {
      m_payload[i] ^= rhs.m_payload[i];
    }
    return *this;
  }

  void rebind(SecretVec&& payload) noexcept { m_payload = std::move(payload); }
  SecretVec take_payload() noexcept { return std::move(m_payload); }
  const SecretVec& payload() const noexcept { return m_payload; }

  // 本地重构（明文测试/调试专用）：本份额 XOR 对端 = 秘密 bit。
  BooleanShare reveal_local(const BooleanShare& peer) const& {
    BooleanShare out;
    out.m_payload.resize(m_payload.size());
    for (std::size_t i = 0; i < m_payload.size(); ++i) {
      out.m_payload[i] = m_payload[i] ^ peer.m_payload[i];
    }
    return out;
  }

private:
  SecretVec m_payload;
};

using BooleanSharePlain = BooleanShare<Plain>;

// ---- 秘密拆分（bit，零 crypto 依赖接口）----
//
// split_bit_secret(x_bits, mask_bits, n)：返回两个 BooleanShare [x^mask, mask]
// （Z_2 加法份额；两份 XOR == x）。mask 载荷每元素为 0 或 1（LSB）。
template <AuthLevel A = Plain>
std::pair<BooleanShare<A>, BooleanShare<A>> split_bit_secret(
    const std::uint64_t* x, const std::uint64_t* mask, std::size_t n) {
  static_assert(std::is_same_v<A, Plain>,
                "authenticated split_bit_secret lands in M4 (§7.3)");
  BooleanShare<A> sa, sb;
  SecretVec pa(n), pb(n);
  for (std::size_t i = 0; i < n; ++i) {
    pa[i] = (x[i] ^ mask[i]) & 1ull;  // LSB（确保高位零，BooleanShare 不变量）
    pb[i] = mask[i] & 1ull;
  }
  sa.rebind(std::move(pa));
  sb.rebind(std::move(pb));
  return {std::move(sa), std::move(sb)};
}

}  // namespace sharea

#endif  // SHAREA_SHARE_BOOLEAN_H_
