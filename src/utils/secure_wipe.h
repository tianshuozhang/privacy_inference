// utils/secure_wipe.h —— 秘密数据的安全存储与擦除（coding-standard.md §4.2）
//
// 规则（§4.2）：
// - 密钥/份额/FSS key/Beaver triple 等秘密数据的存储类型只有两种：
//   栈上 SecureBuffer<N>（定长）或堆上 std::vector<uint64_t, SecureZeroAllocator<uint64_t>>
//   （别名 SecretVec）；
// - secure_zero：memset 经 volatile 函数指针调用（或平台 memset_s/explicit_bzero），
//   编译器不可优化掉擦除；
// - move 后源对象必须同样擦除（move 只是转移所有权，源内存里的字节还在）；
// - 禁止裸 std::vector<uint64_t> 存秘密、禁止秘密经过 std::string。
#ifndef SHAREA_UTILS_SECURE_WIPE_H_
#define SHAREA_UTILS_SECURE_WIPE_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace sharea {

// 不可优化的内存擦除（coding-standard.md §4.2）。
//
// 实现要点：把 memset 的地址写入 volatile 函数指针再经它调用——编译器无法
// 证明被调函数无副作用，故不能把"擦除后写入即死"的缓冲区擦除优化掉。
// 平台优先级：C11 memset_s > POSIX explicit_bzero > volatile 函数指针 memset。
//
// CT 说明：本函数不是常量时间要求对象（擦除本身不是秘密相关分支，§4.2 注）。
void secure_zero(void* p, std::size_t n) noexcept;

// secure_zero 的模板封装：擦除对象自身（非递归成员）。
template <typename T>
void secure_zero_obj(T& obj) noexcept {
  if constexpr (std::is_trivially_copyable_v<T>) {
    secure_zero(&obj, sizeof(T));
  } else {
    // 非平凡类型：编译错误——逐成员擦除由类型自身的析构/移动负责
    // （如 SecureBuffer 的 move、SecretVec 的 deallocator）。
    static_assert(sizeof(T) == 0,
                  "secure_zero_obj requires trivially copyable T; "
                  "non-trivial types own their wipe discipline");
  }
}

// SecureZeroAllocator：析构路径自动清零的分配器（coding-standard.md §4.2）。
// construct/dealloc 前清零——deallocate 与 destroy 之外，被移动后即将释放的
// 内存一律先擦除。
template <typename T>
struct SecureZeroAllocator {
  static_assert(std::is_trivially_copyable_v<T>,
                "SecureZeroAllocator requires trivially copyable value type "
                "(secret payloads are raw ring elements / bytes)");

  using value_type = T;

  SecureZeroAllocator() noexcept = default;

  template <typename U>
  SecureZeroAllocator(const SecureZeroAllocator<U>&) noexcept {}

  T* allocate(std::size_t n) {
    return std::allocator<T>{}.allocate(n);
  }

  // 释放前不可优化擦除整块内存（§4.2：堆上秘密残留是已知读侧信道面）。
  void deallocate(T* p, std::size_t n) noexcept {
    secure_zero(p, n * sizeof(T));
    std::allocator<T>{}.deallocate(p, n);
  }

  template <typename U>
  bool operator==(const SecureZeroAllocator<U>&) const noexcept {
    return true;
  }

  template <typename U>
  bool operator!=(const SecureZeroAllocator<U>&) const noexcept {
    return false;
  }
};

// 堆上秘密数据的标准容器（§4.2：裸 std::vector<uint64_t> 禁止存秘密）。
using SecretVec = std::vector<std::uint64_t, SecureZeroAllocator<std::uint64_t>>;

// SecureBuffer<N>：定长栈上秘密缓冲（coding-standard.md §4.2）。
//
// - 固定容量 N（编译期），单块连续存储，无堆分配；
// - 析构擦除全部缓冲（active_ 与 tail padding 一并清零——擦除按整块
//   raw buffer 进行，不按逻辑 size，防止"长度信息+残留字节"组合泄露）；
// - move 构造/move 赋值后源缓冲显式清零（§4.2：move 只转移所有权，
//   源内存里的字节还在）；
// - 不可拷贝（拷贝秘密缓冲几乎必然是事故）。
template <typename T, std::size_t N>
class SecureBuffer {
  static_assert(std::is_trivially_copyable_v<T>,
                "SecureBuffer requires trivially copyable T");
  static_assert(N > 0, "SecureBuffer capacity must be positive");

public:
  using value_type = T;
  static constexpr std::size_t kCapacity = N;

  SecureBuffer() noexcept = default;

  ~SecureBuffer() { wipe(); }

  SecureBuffer(const SecureBuffer&) = delete;
  SecureBuffer& operator=(const SecureBuffer&) = delete;

  // move 后源清零（§4.2 强制）。
  SecureBuffer(SecureBuffer&& other) noexcept : size_(other.size_) {
    std::memcpy(raw_, other.raw_, other.size_ * sizeof(T));
    other.wipe();
  }

  SecureBuffer& operator=(SecureBuffer&& other) noexcept {
    if (this != &other) {
      wipe();
      size_ = other.size_;
      std::memcpy(raw_, other.raw_, other.size_ * sizeof(T));
      other.wipe();
    }
    return *this;
  }

  std::size_t size() const noexcept { return size_; }

  constexpr std::size_t capacity() const noexcept { return N; }

  bool empty() const noexcept { return size_ == 0; }

  T* data() noexcept { return raw_; }

  const T* data() const noexcept { return raw_; }

  T& operator[](std::size_t i) noexcept {
    assert(i < size_ && "SecureBuffer index out of range");
    return raw_[i];
  }

  const T& operator[](std::size_t i) const noexcept {
    assert(i < size_ && "SecureBuffer index out of range");
    return raw_[i];
  }

  T* begin() noexcept { return raw_; }
  T* end() noexcept { return raw_ + size_; }
  const T* begin() const noexcept { return raw_; }
  const T* end() const noexcept { return raw_ + size_; }

  // 追加一个元素；满则返回 false（Result 不引入——容器边界是内部不变量层，
  // 且本类型无异常路径，布尔结果即可；上层协议逻辑包 Result）。
  bool push_back(T v) noexcept {
    if (size_ >= N) {
      return false;
    }
    raw_[size_] = v;
    ++size_;
    return true;
  }

  void clear() noexcept { wipe(); }

  // 填充前 size 个元素为 v（初始化用途）。
  void fill(std::size_t n, T v) noexcept {
    if (n > N) {
      n = N;
    }
    for (std::size_t i = 0; i < n; ++i) {
      raw_[i] = v;
    }
    size_ = n;
  }

  // 逻辑 size 变更（缩小/放大均不擦除尾部——擦除由析构/move 全量负责；
  // shrink 只减少可见长度）。
  void resize(std::size_t n) noexcept {
    if (n > N) {
      n = N;
    }
    size_ = n;
  }

  // 整块擦除（公开：协议对象可在"提前失效"路径主动调用）。
  void wipe() noexcept {
    secure_zero(raw_, sizeof(raw_));
    size_ = 0;
  }

private:
  static_assert(sizeof(T) > 0, "T must be complete");

  T raw_[N]{};
  std::size_t size_ = 0;
};

}  // namespace sharea

#endif  // SHAREA_UTILS_SECURE_WIPE_H_
