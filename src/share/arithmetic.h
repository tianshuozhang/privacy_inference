// share/arithmetic.h —— 加法秘密分享核心代数（development-plan.md §5.2 职责宪章、
// §6.1-5；coding-standard.md §4.2 SecretVec 强制、§4.4 SCL_WRAPAROUND 标注）
//
// 职责宪章（§5.2）：份额类型代数（加、数乘、A↔B、截断）及其协议；随机性经
// MaterialPool；不做具体算子逻辑；不 include crypto 协议头。
//
// 随机性决策（主文档 §5.1-4 + PROGRESS 6.1-5 定稿）：share 零 crypto 依赖——
// 拆分随机 mask 由本层接口显式收参（share_secret(x, mask)），mask 的生成归
// 上层（sim/runtime 经 MaterialPool 的 LocalMaterialSource generator 或调用方）。
// 本头因此不 include crypto/prg（check-deps 规则 2：share 禁 crypto/* 全部头）。
//
// 环类型（主文档 §2.1）：Z_{2^64} 主环 + Z_{2^32} 小环（Nimbus 路线）。
// RingT concept（coding-standard §3：concepts 鼓励；主文档机制二模板核心）把
// "环必须提供什么"写进类型系统。
//
// AuthLevel（主文档 §7.3：M1 就进类型系统）：A=Plain 零开销编译路径（本任务
// 唯一落地语义）；A=MacTag/ZkTag 为 M4 特化占位（static_assert 拒绝提前使用）。
#ifndef SHAREA_SHARE_ARITHMETIC_H_
#define SHAREA_SHARE_ARITHMETIC_H_

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "share/auth.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea {

// ---- 环 tag 类型（development-plan.md §2.1 算术体系）----
//
// 环元素以 uint64_t/uint32_t 无符号值承载（coding-standard §4.4：环运算只允许
// 无符号类型——有意环绕；有符号溢出是 UB 且混淆 UBSan 语义）。tag 类型自身
// 是空类型（[[no_unique_address]] 压缩），环语义由特化 trait 提供属性。

// Z_{2^64} 环 tag（主环）。
struct Z64 {};

// Z_{2^32} 环 tag（小环，Nimbus 路线预留；M1 不激活，特化以完整定义给出——
// RingT concept 可见性需要）。
struct Z32 {};

// RingTraits<R>：环 tag -> 环属性特化点。
// 新环扩展（机制二：Z64/Z32 及未来自定义环）= 新增 tag + 特化本 trait，
// AdditiveShare 全部代数随之可用。
template <typename R>
struct RingTraits;

template <>
struct RingTraits<Z64> {
  using Element = std::uint64_t;  // 环元素类型（无符号，§4.4）
  static constexpr unsigned kBits = 64;
};

template <>
struct RingTraits<Z32> {
  using Element = std::uint32_t;
  static constexpr unsigned kBits = 32;
};

// RingT concept（coding-standard §3 鼓励；主文档机制二）：环 tag 必须有
// 完整特化且元素为无符号整数（§4.4）。
template <typename R>
concept RingT = requires {
  typename RingTraits<R>::Element;
  requires std::unsigned_integral<typename RingTraits<R>::Element>;
  { RingTraits<R>::kBits } -> std::convertible_to<unsigned>;
};

// ---- 加法分享（development-plan.md §6.1-5：AdditiveShare<Z64, Plain>）----
//
// - 底层存储 SecretVec（coding-standard §4.2 强制：析构/deallocate 前自动
//   清零；裸 std::vector<uint64_t> 存秘密违规）；
// - 模板参数 R：环 tag（Z64 默认，主文档机制二）；A：AuthLevel tag
//   （Plain/MacTag/ZkTag，M1 只落地 Plain 语义）；
// - 向量语义：一个 AdditiveShare 承载 n 个同环元素的份额（模型张量展平）；
// - 零 crypto 依赖：不生成随机性（拆分接口收 mask 参数，见上）。
template <RingT R = Z64, AuthLevel A = Plain>
class AdditiveShare {
public:
  using Element = typename RingTraits<R>::Element;

  // M1 落地 Z64（主文档 §6.1-5）；Z32 环 tag/特化已进类型系统（RingT 可见），
  // AdditiveShare 的 Z32 打包/解包工具 M2 激活（编码注记见 m_payload）。
  static_assert(RingTraits<R>::kBits == 64,
                "AdditiveShare<Z32> packing lands in M2 (Z64-only in M1)");

  // 空份额（Shape 语义：0 元素）。显式构造（P2：避免隐式从 int 构造）。
  AdditiveShare() noexcept = default;

  // 从已构造好的份额载荷构造（move；SecretVec move 转移所有权，源由
  // SecretVec move 语义保证无残留双份——见 utils/secure_wipe.h 注记）。
  explicit AdditiveShare(SecretVec&& payload) noexcept : m_payload(std::move(payload)) {}

  AdditiveShare(const AdditiveShare&) = delete;
  AdditiveShare& operator=(const AdditiveShare&) = delete;
  AdditiveShare(AdditiveShare&&) noexcept = default;
  AdditiveShare& operator=(AdditiveShare&&) noexcept = default;
  ~AdditiveShare() = default;  // SecretVec 析构自动清零（§4.2）

  std::size_t size() const noexcept { return m_payload.size(); }
  bool empty() const noexcept { return m_payload.empty(); }

  // 只读载荷视图（值语义消费；写访问仅经本类代数运算与 rebind）。
  // Element 与 SecretVec 槽同为 uint64_t（kBits==64 static_assert 保证，
  // 无类型双关——P3：reinterpret_cast 只允许出现在隔离区）。
  const Element* data() const noexcept { return m_payload.data(); }
  const Element& operator[](std::size_t i) const noexcept { return data()[i]; }

  // ---- 加法（本地份额对齐相加，主文档 §6.1-5）----
  // SCL_WRAPAROUND: Z_{2^bits} 环加法，有意环绕（依据 development-plan §2.1）。
  AdditiveShare operator+(const AdditiveShare& rhs) const& {
    // 内部不变量：长度一致由调用方（ops 层）保证——本函数为热路径代数原语，
    // shape 校验在 kernel 外壳（coding-standard §7.4 外壳校验+内核无分支分层）。
    AdditiveShare out;
    out.m_payload.resize(m_payload.size());
    for (std::size_t i = 0; i < m_payload.size(); ++i) {
      out.m_payload[i] = m_payload[i] + rhs.m_payload[i];
    }
    return out;
  }

  // 数乘公开常数 c（环标量；c 是公开值——秘密数乘需要乘法协议，M1 kernel
  // 范围外，任务边界注记）。
  // SCL_WRAPAROUND: Z_{2^bits} 环数乘，有意环绕（同上）。
  AdditiveShare scale(Element c) const& {
    AdditiveShare out;
    out.m_payload.resize(m_payload.size());
    for (std::size_t i = 0; i < m_payload.size(); ++i) {
      out.m_payload[i] = m_payload[i] * c;
    }
    return out;
  }

  // 就地逐元素加上另一份额（缩放层/聚合的免拷贝路径）。
  // SCL_WRAPAROUND: 环加法，有意环绕（同上）。
  AdditiveShare& operator+=(const AdditiveShare& rhs) & {
    // 内部不变量：长度一致（同 operator+ 注记）。
    for (std::size_t i = 0; i < m_payload.size(); ++i) {
      m_payload[i] += rhs.m_payload[i];
    }
    return *this;
  }

  // 原地替换载荷（MaterialHandle data 的 move 接入；type-erased 边界复原用）。
  void rebind(SecretVec&& payload) noexcept { m_payload = std::move(payload); }

  // 载荷 move 取出（进 MaterialHandle 池化路径）。
  SecretVec take_payload() noexcept { return std::move(m_payload); }

  // 载荷只读引用（share 内部 A↔B/truncation 协议消费）。
  const SecretVec& payload() const noexcept { return m_payload; }

  // 本地重构（明文测试/调试专用——主文档 §6.1-5 "重构 reveal（本地两方份额
  // 相加——明文测试用）"）：本份额 + 对端份额 = 秘密。**非协议 reveal**（真实
  // reveal 会泄露，仅限本地测试与明文对拍场景）。
  // SCL_WRAPAROUND: 环加法，有意环绕（同上）。
  AdditiveShare reveal_local(const AdditiveShare& peer) const& {
    AdditiveShare out;
    out.m_payload.resize(m_payload.size());
    for (std::size_t i = 0; i < m_payload.size(); ++i) {
      out.m_payload[i] = m_payload[i] + peer.m_payload[i];
    }
    return out;
  }

private:
  // 份额载荷（秘密数据：SecretVec，§4.2 强制；析构自动清零）。
  // 载荷槽固定 uint64_t（Z64 元素与槽同型；Z32 打包工具 M2，见类级
  // static_assert）。
  SecretVec m_payload;
};

// 常用别名：AdditiveShare<Z64, Plain>（M1 主档——主文档 §6.1-5 的默认形态）。
using AdditiveShareZ64Plain = AdditiveShare<Z64, Plain>;

// ---- 秘密拆分（零 crypto 依赖接口，本任务定稿设计）----
//
// split_secret<Z64, Plain>(x_vec, mask_vec)：调用方传入 mask（上层经
// MaterialPool/LocalMaterialSource 生成——share 层不做随机性生成），返回
// 两个份额 [x+mask, -mask]（两份相加（模 2^bits）== x，PBT 核心属性）。
// mask 载荷按环元素逐元素给出（uint64_t；Z32 时高 32 位应为零——上层生成
// 契约，本函数不校验（热路径；Z32 未激活，M2 激活时补））。
// SCL_WRAPAROUND: 环加减法，有意环绕（依据 development-plan §2.1）。
template <RingT R = Z64, AuthLevel A = Plain>
std::pair<AdditiveShare<R, A>, AdditiveShare<R, A>> split_secret(
    const std::uint64_t* x, const std::uint64_t* mask, std::size_t n) {
  static_assert(std::is_same_v<A, Plain>,
                "authenticated split_secret lands in M4 (development-plan §7.3)");
  AdditiveShare<R, A> sa;
  AdditiveShare<R, A> sb;
  SecretVec pa(n);
  SecretVec pb(n);
  for (std::size_t i = 0; i < n; ++i) {
    pa[i] = x[i] + mask[i];  // SCL_WRAPAROUND: 环加法（有意环绕）
    pb[i] = 0 - mask[i];     // SCL_WRAPAROUND: 环取负（有意环绕）
  }
  sa.rebind(std::move(pa));
  sb.rebind(std::move(pb));
  return {std::move(sa), std::move(sb)};
}

}  // namespace sharea

#endif  // SHAREA_SHARE_ARITHMETIC_H_
