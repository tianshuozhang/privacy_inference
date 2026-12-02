// utils/result.h —— 全库统一错误处理（coding-standard.md §5.1）
//
// 设计要点：
// - [[nodiscard]] 强制：忽略 Result 是 bug（§5.1）；
// - 无异常传播：crypto/share/ops/runtime 层全部用 Result<T>（§3 异常黑名单），
//   本头文件自身不 throw；
// - SCL_TRY(decl, expr) / SCL_UNWRAP(expr)：显式解包宏，展开为赋值 + 提前
//   return err，模式固定、可 grep、无异常；
// - Status = Result<void>：无值场景；
// - SclError{SclErrorCode, msg}：错误码分类；消息只含类别 + 公开上下文
//   （§4.8：禁止 echo 秘密相关字段/内存地址）。
#ifndef SHAREA_UTILS_RESULT_H_
#define SHAREA_UTILS_RESULT_H_

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>

namespace sharea {

// 错误类别枚举（供上层分支；消息不承载分支信息）。
// 命名遵循规范 §2.1：enum class + kPascalCase 值。
enum class SclErrorCode : std::uint8_t {
  kInvalidArgument,     // 参数非法
  kShapeMismatch,       // shape 不匹配（消息只含 shape 数字，公开上下文）
  kChannelClosed,       // 通信断开/超时
  kMaterialShortage,    // 离线物料不足（MaterialPool acquire 失败）
  kVerificationFailed,  // MAC/一致性校验失败（不输出实际/期望值，§4.8）
  kUnsupported,         // 后端/环/安全等级不支持
  kInternal,            // 内部不变量破坏（编程错误路径）
};

// 全库统一错误类型（coding-standard.md §5.1）。
struct SclError {
  SclErrorCode code = SclErrorCode::kInternal;
  std::string msg;  // 类别 + 公开上下文；禁止秘密字段/内存地址（§4.8）
};

// Result<T>：可预期失败的统一通道（coding-standard.md §5.1）。
//
// - ok 态持有 T，err 态持有 SclError（union + 手动生命周期管理）；
// - value()/error() 在错误状态下使用是编程错误：debug assert + std::abort
//   （§5.1 panic 白名单；release 下也无合法值可返回，快速失败比继续危险小）；
// - 本类型不是秘密数据的存储容器（秘密存储归 secure_wipe.h，§4.2），
//   故析构无需安全擦除。
template <typename T>
class [[nodiscard]] Result {
  static_assert(!std::is_void_v<T>, "use sharea::Status for the void case");

public:
  static Result ok(T&& v) { return Result(kOkTag{}, std::move(v)); }

  static Result ok(const T& v) { return Result(kOkTag{}, v); }

  static Result err(SclError e) { return Result(kErrTag{}, std::move(e)); }

  Result(const Result& other) : is_ok_(other.is_ok_) {
    if (is_ok_) {
      new (&storage_.value) T(other.storage_.value);
    } else {
      new (&storage_.error) SclError(other.storage_.error);
    }
  }

  Result(Result&& other) noexcept : is_ok_(other.is_ok_) {
    if (is_ok_) {
      new (&storage_.value) T(std::move(other.storage_.value));
    } else {
      new (&storage_.error) SclError(std::move(other.storage_.error));
    }
  }

  Result& operator=(const Result& other) {
    if (this != &other) {
      Result tmp(other);
      *this = std::move(tmp);
    }
    return *this;
  }

  Result& operator=(Result&& other) noexcept {
    if (this != &other) {
      destroy();
      is_ok_ = other.is_ok_;
      if (is_ok_) {
        new (&storage_.value) T(std::move(other.storage_.value));
      } else {
        new (&storage_.error) SclError(std::move(other.storage_.error));
      }
    }
    return *this;
  }

  ~Result() { destroy(); }

  bool is_ok() const noexcept { return is_ok_; }

  bool is_err() const noexcept { return !is_ok_; }

  // ok 态取值；err 态是编程错误（assert + abort）。
  // ref-qualifier 全集（M1-6.1-7 NCS 实测修正）：&& 重载给 SCL_TRY 等
  // 移动语义消费路径取 T&&（move-only 类型如 AdditiveShare 的赋值需要）；
  // &/const& 维持既有左值语义。
  T& value() & noexcept {
    assert(is_ok_ && "Result::value() called on err state");
    if (!is_ok_) {
      std::abort();
    }
    return storage_.value;
  }

  const T& value() const & noexcept {
    assert(is_ok_ && "Result::value() called on err state");
    if (!is_ok_) {
      std::abort();
    }
    return storage_.value;
  }

  T&& value() && noexcept {
    assert(is_ok_ && "Result::value() called on err state");
    if (!is_ok_) {
      std::abort();
    }
    return std::move(storage_.value);
  }

  // err 态取错误（拷贝；避免调用方持有内部引用后继续操作本对象）；
  // ok 态调用是编程错误（assert + abort）。
  SclError error() const noexcept {
    assert(!is_ok_ && "Result::error() called on ok state");
    if (is_ok_) {
      std::abort();
    }
    return storage_.error;
  }

  explicit operator bool() const noexcept { return is_ok_; }

private:
  struct kOkTag {};
  struct kErrTag {};

  Result(kOkTag, T&& v) : is_ok_(true) { new (&storage_.value) T(std::move(v)); }
  Result(kOkTag, const T& v) : is_ok_(true) { new (&storage_.value) T(v); }
  Result(kErrTag, SclError&& e) : is_ok_(false) {
    new (&storage_.error) SclError(std::move(e));
  }

  void destroy() noexcept {
    if (is_ok_) {
      storage_.value.~T();
    } else {
      storage_.error.~SclError();
    }
  }

  bool is_ok_;
  union Storage {
    constexpr Storage() {}
    ~Storage() {}
    T value;
    SclError error;
  } storage_;
};

// Status = Result<void>：无值场景（coding-standard.md §5.1）。
// 以 bool 作 payload 复用 Result<T>（接口与 Result<T> 对齐）。
class [[nodiscard]] Status {
public:
  static Status ok() { return Status(Result<bool>::ok(true)); }

  static Status err(SclError e) {
    return Status(Result<bool>::err(std::move(e)));
  }

  bool is_ok() const noexcept { return impl_.is_ok(); }

  bool is_err() const noexcept { return impl_.is_err(); }

  SclError error() const noexcept { return impl_.error(); }

  explicit operator bool() const noexcept { return is_ok(); }

private:
  explicit Status(Result<bool>&& impl) : impl_(std::move(impl)) {}

  Result<bool> impl_;
};

namespace scl_try_detail {

// 错误转发器：SCL_TRY/SCL_UNWRAP 宏 err 态提前 return 的载体。
//
// 为什么需要它：宏无法拿到所在函数的返回类型（Result<U> 或 Status），
// 而错误透传要求 return 语句直接产出该类型（§5.2：错误逐层透传不重写消息）。
// 方案：宏 return 一个 ErrorForwarder 临时对象，由返回类型对应的隐式转换
// 运算符完成构造。这是全库唯一一处隐式转换（P2 的 sanctioned 例外），理由：
// - 只服务于宏展开代码（手写 return ErrorForwarder{...} 与宏不可区分，但
//   ErrorForwarder 构造为私有 + 只能经由宏内调用的 forward_err 构造）；
// - 转换运算符 && 限定：只允许从宏 return 的右值转换，杜绝存下来再转换。
class ErrorForwarder {
public:
  template <typename U>
  operator Result<U>() const&& noexcept {
    return Result<U>::err(std::move(err_));
  }

  operator Status() const&& noexcept { return Status::err(std::move(err_)); }

private:
  friend ErrorForwarder forward_err(SclError&&) noexcept;

  explicit ErrorForwarder(SclError&& e) noexcept : err_(std::move(e)) {}

  SclError err_;
};

inline ErrorForwarder forward_err(SclError&& e) noexcept {
  return ErrorForwarder(std::move(e));
}

}  // namespace scl_try_detail

}  // namespace sharea

// ---- 解包宏（coding-standard.md §5.1）----
//
// SCL_TRY(decl, expr)：语句位置使用。
//   decl 是变量声明形式（无初始化器），如 auto x、auto& y；
//   expr 是 Result<T> 右值（通常是函数返回值）。
//   ok 态：decl 被声明并赋值为 expr 的值，继续执行；
//   err 态：提前 return err（转发到所在函数的返回类型，见 ErrorForwarder）。
//
// 用法：
//   sharea::Status MatMulOt::online(...) {
//     SCL_TRY(auto x, check_input_shape(in, m_shape));  // 失败 -> return err
//     ...
//   }
//
// 注意：decl 不能带初始化器（展开为 "decl = <value>"）。
#define SCL_TRY(decl, expr)                                                   \
  auto scl_try_result_ = (expr);                                              \
  if (scl_try_result_.is_err()) {                                             \
    return ::sharea::scl_try_detail::forward_err(scl_try_result_.error());      \
  }                                                                           \
  decl = std::move(scl_try_result_).value()

// SCL_UNWRAP(expr)：语句位置使用；ok 态丢弃值（用于"只关心失败与否"的调用，
// 如 SCL_UNWRAP(channel.send(buf));），err 态提前 return err。
// 值解包一律用 SCL_TRY(decl, expr)。
#define SCL_UNWRAP(expr)                                                    \
  if (auto scl_unwrap_result_ = (expr); scl_unwrap_result_.is_err()) {     \
    return ::sharea::scl_try_detail::forward_err(scl_unwrap_result_.error()); \
  }

#endif  // SHAREA_UTILS_RESULT_H_
