// tests/smoke_test.cc —— M1-6.1-1 最小闭环冒烟测试
//
// 覆盖（任务验收标准）：
// 1. Result<T> ok/err 构造、is_ok/is_err、value/error、[[nodiscard]] 编译期生效；
// 2. SCL_TRY / SCL_UNWRAP 宏：ok 路径取值、err 路径提前 return 错误透传；
// 3. Status = Result<void> 语义；
// 4. SecureBuffer：构造、push_back、move 后源缓冲字节全 0；
// 5. secure_zero：擦除后字节全 0；
// 6. SecretVec（SecureZeroAllocator）：容器功能正确性（释放清零由 allocator
//    实现保证，运行后不可观测已释放内存）。
//
// 形式：简单独立 assert main，输出 PASS（不引入 GoogleTest——6.1-3 前不引第三方，
// 任务验收要求）。assert 在 Release（NDEBUG）下被编译掉，会导致 -Wunused-variable
// 误报与"测试被编译掉"——测试必须永远生效，故用自定义 SCL_TEST_CHECK
// （coding-standard §5.1：assert 只做内部不变量，输入校验/测试断言不走 assert）。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace {

// 测试断言：任何构建类型下都生效（不走 NDEBUG assert，coding-standard §5.1）。
// 失败即打印并 exit(1)——冒烟测试语义，适用于任意函数返回类型。
#define SCL_TEST_CHECK(cond)                                              \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "SMOKE FAIL: %s (%s:%d)\n", #cond, __FILE__,  \
                   __LINE__);                                             \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

sharea::Result<int> ok_value(int v) { return sharea::Result<int>::ok(v); }

sharea::Result<int> err_value() {
  return sharea::Result<int>::err(
      {sharea::SclErrorCode::kInvalidArgument, "smoke: invalid argument"});
}

sharea::Status ok_status() { return sharea::Status::ok(); }

sharea::Status err_status() {
  return sharea::Status::err(
      {sharea::SclErrorCode::kMaterialShortage, "smoke: material shortage"});
}

// SCL_TRY 用于返回 Result<T> 的函数（错误透传）
sharea::Result<int> try_result_consumer(int mode) {
  SCL_TRY(auto x, mode == 0 ? ok_value(41) : err_value());
  return sharea::Result<int>::ok(x + 1);
}

// SCL_TRY 用于返回 Status 的函数
sharea::Status try_status_consumer(int mode) {
  SCL_TRY(auto x, mode == 0 ? ok_value(7) : err_value());
  SCL_TEST_CHECK(x == 7);
  return sharea::Status::ok();
}

// SCL_UNWRAP：只关心失败与否
sharea::Status unwrap_consumer(int mode) {
  SCL_UNWRAP(mode == 0 ? ok_status() : err_status());
  return sharea::Status::ok();
}

int test_result_basic() {
  auto r_ok = ok_value(42);
  SCL_TEST_CHECK(r_ok.is_ok());
  SCL_TEST_CHECK(!r_ok.is_err());
  SCL_TEST_CHECK(r_ok.value() == 42);

  auto r_err = err_value();
  SCL_TEST_CHECK(r_err.is_err());
  SCL_TEST_CHECK(r_err.error().code == sharea::SclErrorCode::kInvalidArgument);
  SCL_TEST_CHECK(r_err.error().msg == "smoke: invalid argument");

  // move 语义
  auto r_moved = std::move(r_ok);
  SCL_TEST_CHECK(r_moved.value() == 42);

  // 拷贝
  auto r_copy = r_moved;
  SCL_TEST_CHECK(r_copy.value() == 42);
  return 0;
}

int test_status() {
  auto ok = ok_status();
  SCL_TEST_CHECK(ok.is_ok());
  SCL_TEST_CHECK(static_cast<bool>(ok));

  auto err = err_status();
  SCL_TEST_CHECK(err.is_err());
  SCL_TEST_CHECK(err.error().code == sharea::SclErrorCode::kMaterialShortage);
  return 0;
}

int test_try_macros() {
  // ok 路径
  auto r = try_result_consumer(0);
  SCL_TEST_CHECK(r.is_ok());
  SCL_TEST_CHECK(r.value() == 42);

  // err 路径：Result<int> -> Result<int> 错误透传（消息不重写，§5.2）
  auto r2 = try_result_consumer(1);
  SCL_TEST_CHECK(r2.is_err());
  SCL_TEST_CHECK(r2.error().code == sharea::SclErrorCode::kInvalidArgument);
  SCL_TEST_CHECK(r2.error().msg == "smoke: invalid argument");

  // Status 返回 + Result 输入（SCL_TRY）
  SCL_TEST_CHECK(try_status_consumer(0).is_ok());
  SCL_TEST_CHECK(try_status_consumer(1).is_err());

  // SCL_UNWRAP
  SCL_TEST_CHECK(unwrap_consumer(0).is_ok());
  SCL_TEST_CHECK(unwrap_consumer(1).is_err());
  return 0;
}

int test_secure_buffer() {
  sharea::SecureBuffer<std::uint64_t, 4> buf;
  SCL_TEST_CHECK(buf.empty());
  SCL_TEST_CHECK(buf.size() == 0);
  SCL_TEST_CHECK(buf.capacity() == 4);

  SCL_TEST_CHECK(buf.push_back(0x1111111111111111ULL));
  SCL_TEST_CHECK(buf.push_back(0x2222222222222222ULL));
  SCL_TEST_CHECK(buf.size() == 2);
  SCL_TEST_CHECK(buf[0] == 0x1111111111111111ULL);
  SCL_TEST_CHECK(buf[1] == 0x2222222222222222ULL);

  // move 构造：目的缓冲接管数据，源缓冲字节全 0（§4.2：move 后源清零）
  sharea::SecureBuffer<std::uint64_t, 4> dst(std::move(buf));
  SCL_TEST_CHECK(dst.size() == 2);
  SCL_TEST_CHECK(dst[0] == 0x1111111111111111ULL);
  SCL_TEST_CHECK(dst[1] == 0x2222222222222222ULL);

  // 源缓冲整块清零断言（验收标准：move 后源缓冲字节为 0）
  for (std::size_t i = 0; i < 4; ++i) {
    SCL_TEST_CHECK(buf.data()[i] == 0);  // 验证 move 后源清零（§4.2）
  }
  SCL_TEST_CHECK(buf.size() == 0);

  // move 赋值同语义
  sharea::SecureBuffer<std::uint64_t, 4> dst2;
  dst2.push_back(0xdeadbeefdeadbeefULL);
  dst2 = std::move(dst);
  SCL_TEST_CHECK(dst2.size() == 2);
  SCL_TEST_CHECK(dst2[0] == 0x1111111111111111ULL);
  for (std::size_t i = 0; i < 4; ++i) {
    SCL_TEST_CHECK(dst.data()[i] == 0);
  }
  return 0;
}

int test_secure_zero() {
  std::uint8_t bytes[16];
  std::memset(bytes, 0xAB, sizeof(bytes));
  sharea::secure_zero(bytes, sizeof(bytes));
  for (std::size_t i = 0; i < sizeof(bytes); ++i) {
    SCL_TEST_CHECK(bytes[i] == 0);
  }

  // 边界：空指针/零长度不崩溃
  sharea::secure_zero(nullptr, 0);

  // 多字擦除
  std::uint64_t words[4] = {1, 2, 3, 4};
  sharea::secure_zero(words, sizeof(words));
  for (auto w : words) {
    SCL_TEST_CHECK(w == 0);
  }
  return 0;
}

int test_secret_vec() {
  sharea::SecretVec v;
  v.push_back(0x0123456789abcdefULL);
  v.push_back(0xfedcba9876543210ULL);
  SCL_TEST_CHECK(v.size() == 2);
  SCL_TEST_CHECK(v[0] == 0x0123456789abcdefULL);
  SCL_TEST_CHECK(v[1] == 0xfedcba9876543210ULL);
  // 释放路径的清零由 SecureZeroAllocator::deallocate 保证（实现层面）；
  // 已释放内存不可安全观测，此处验证容器功能正确性。
  return 0;
}

}  // namespace

int main() {
  if (test_result_basic() != 0) {
    return 1;
  }
  if (test_status() != 0) {
    return 1;
  }
  if (test_try_macros() != 0) {
    return 1;
  }
  if (test_secure_buffer() != 0) {
    return 1;
  }
  if (test_secure_zero() != 0) {
    return 1;
  }
  if (test_secret_vec() != 0) {
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
