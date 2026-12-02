// share/erased.h —— 接口边界的类型擦除 Share / InputArg / InputKind
// （development-plan.md §5.3 机制二、§5.5 输入形态；coding-standard.md §4.2）
//
// ============ 布局决策（M1-6.1-7 任务书"接口类型补全"落地） ============
// registry/backend.h 前置声明 PartyCtx/MaterialPool/InputArg/Share 且 registry 零上层依赖
// （check-deps 规则 5），实类型必须定义在允许依赖 runtime 的层：
//   - PartyCtx -> runtime/party_ctx.h（Party& + MaterialPool& 聚合，runtime 职责）；
//   - Share/InputArg/InputKind -> 本头（share/erased.h）。
// 理由：Share 的内部表示 = type-erased AdditiveShare<Z64, Plain>（环 Z64、
// AuthId::kPlain、SecretVec 载荷）——"份额类型擦除包装"归属份额代数层（职责
// 宪章 §5.2）；InputArg{InputKind, Share/明文} 是 Share 的输入形态描述，与 Share
// 同文件内聚。share 依赖 runtime 已是既有事实（truncation 收 Party&；
// check-deps 规则 2 只禁 share include crypto/*，不禁 runtime）；本头零 crypto。
// ops/ 算子壳 include 本头（ops -> share 合法，§5.1-1）。
//
// 机制二落地说明：虚接口边界统一 type-erased Share，库内部热路径保持模板化
// （AdditiveShare<RingT, AuthLevel>）——Share 是二者共存的 C++ 落地方案。
// M1 只落地 Z64/Plain 组合（构造点强制）；ring/auth 字段透传（Z32 M2、
// Mac/Zk M4 扩展构造点）。
#ifndef SHAREA_SHARE_ERASED_H_
#define SHAREA_SHARE_ERASED_H_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "registry/backend.h"  // AuthId（纯数据类型，人人可依赖）
#include "share/arithmetic.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea {

// ---- Share：接口边界的类型擦除份额（机制二）----
//
// m_ring：0 = Z64（M1 唯一；RingId 枚举 M2 随 Z32 打包工具一并冻结——
// 字段透传语义，M1 构造点强制组合后不影响对拍）。
// m_payload：秘密载荷（SecretVec，§4.2 强制；析构/deallocate 前自动清零）。
class Share {
 public:
  Share() noexcept = default;
  ~Share() = default;
  Share(const Share&) = delete;
  Share& operator=(const Share&) = delete;
  Share(Share&&) noexcept = default;
  Share& operator=(Share&&) noexcept = default;

  // 从模板化份额构造（接口边界入站收口：虚接口实参打包）。
  explicit Share(AdditiveShareZ64Plain&& s) noexcept
      : m_ring(0), m_auth(AuthId::kPlain), m_payload(s.take_payload()) {}

  std::size_t size() const noexcept { return m_payload.size(); }
  bool empty() const noexcept { return m_payload.empty(); }

  // 只读载荷视图（uint64 环元素；消费方按 ring/auth 元数据解释）。
  const std::uint64_t* data() const noexcept { return m_payload.data(); }
  const std::uint64_t& operator[](std::size_t i) const noexcept {
    return m_payload.data()[i];
  }

  // 还原为模板化份额（接口边界出站收口）。Z64/Plain 组合校验失败返回
  // kUnsupported（不 abort：跨环/跨认证组合传递是可预期调用方错误）。
  [[nodiscard]] Result<AdditiveShareZ64Plain> as_z64_plain() const& {
    if (m_ring != 0 || m_auth != AuthId::kPlain) {
      return Result<AdditiveShareZ64Plain>::err(
          {SclErrorCode::kUnsupported, "Share: not a Z64/Plain share"});
    }
    // AdditiveShare 不可拷贝：SecretVec 拷贝后 move 构造。
    SecretVec copy(m_payload);
    return Result<AdditiveShareZ64Plain>::ok(
        AdditiveShareZ64Plain(std::move(copy)));
  }

  [[nodiscard]] Result<AdditiveShareZ64Plain> as_z64_plain() && {
    if (m_ring != 0 || m_auth != AuthId::kPlain) {
      return Result<AdditiveShareZ64Plain>::err(
          {SclErrorCode::kUnsupported, "Share: not a Z64/Plain share"});
    }
    return Result<AdditiveShareZ64Plain>::ok(
        AdditiveShareZ64Plain(std::move(m_payload)));
  }

  // 元数据（公开值；调度/校验用）。
  int ring() const noexcept { return m_ring; }
  AuthId auth() const noexcept { return m_auth; }

  // 原地替换载荷（后端内部产出复用容器）。
  void rebind(SecretVec&& payload) noexcept { m_payload = std::move(payload); }

 private:
  int m_ring = 0;       // 0 = Z64（M1 唯一；RingId 枚举 M2 冻结）
  AuthId m_auth = AuthId::kPlain;
  SecretVec m_payload;  // 秘密载荷（§4.2）
};

// ---- InputKind：输入形态（development-plan.md §5.5 冻结语义）----
//
// - kShare：本方份额（两方各持一份，秘密对 = 两份之和）；
// - kLocalPlain：本方明文（如 server 持 W——仅本方可见，不上信道）；
// - kPublicConst：公开常量（两方共知）。
// P2 显式原则：把 LocalPlain 误当 Share 传入是明文泄露级错误——后端按 kind
// 分支处理（分支于公开元数据 kind/角色，SCL_CT_PUB 语义）。
enum class InputKind : std::uint8_t {
  kShare,
  kLocalPlain,
  kPublicConst,
};

// ---- InputArg：online() 的单输入（kind + 数据三选一）----
//
// - kShare        -> share（类型擦除份额；两方各传各的份额）；
// - kLocalPlain   -> plain/plain_len（本方明文，仅持有方有意义）；
// - kPublicConst  -> plain/plain_len（公开常量）。
// Share 不可拷贝 -> InputArg 移动语义；调用方原地构造聚合（from_* 工厂）。
struct InputArg {
  InputKind kind = InputKind::kShare;
  Share share;                              // kShare 时有效
  const std::uint64_t* plain = nullptr;      // kLocalPlain/kPublicConst 时有效
  std::size_t plain_len = 0;                 // 同上

  // Share 形态工厂（move 入参）。
  static InputArg from_share(Share&& s) noexcept {
    InputArg a;
    a.kind = InputKind::kShare;
    a.share = std::move(s);
    return a;
  }

  // 明文/公开常量形态工厂（借用指针；调用方保证生命周期覆盖 online 调用）。
  static InputArg from_plain(InputKind kind, const std::uint64_t* p,
                              std::size_t n) noexcept {
    InputArg a;
    a.kind = kind;
    a.plain = p;
    a.plain_len = n;
    return a;
  }
};

}  // namespace sharea

#endif  // SHAREA_SHARE_ERASED_H_
