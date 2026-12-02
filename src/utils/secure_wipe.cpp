// utils/secure_wipe.cpp —— secure_zero 实现（coding-standard.md §4.2）
//
// 实现优先级（§4.2）：
// 1. C11 Annex K memset_s（若有 STDC_WANT_LIB_EXT1，由实现定义可用性）；
// 2. POSIX/Glibc explicit_bzero（_GNU_SOURCE / glibc >= 2.25）；
// 3. 兜底：memset 经 volatile 函数指针调用（编译器无法证明其无副作用，
//    不能把擦除当死代码消除）。
// NCS aarch64 gcc 10.3（glibc 提供 explicit_bzero）走路径 2；其余平台走兜底。
//
// 本文件无秘密相关分支：擦除对象本身不是秘密相关操作（§4.2 注：CT 无所谓）。
#include "utils/secure_wipe.h"

#if defined(__STDC_WANT_LIB_EXT1__)
#include <string.h>
#define SCL_HAVE_MEMSET_S 1
#endif

#if defined(__GLIBC__) && defined(_GNU_SOURCE)
#include <string.h>
#if __GLIBC_PREREQ(2, 25)
#define SCL_HAVE_EXPLICIT_BZERO 1
#endif
#endif

namespace sharea {

void secure_zero(void* p, std::size_t n) noexcept {
  if (p == nullptr || n == 0) {
    return;
  }

#if defined(SCL_HAVE_MEMSET_S)
  memset_s(p, n, 0, n);
#elif defined(SCL_HAVE_EXPLICIT_BZERO)
  explicit_bzero(p, n);
#else
  // volatile 函数指针调用：编译器不能假设被调函数（通过未知地址调用的 memset）
  // 无副作用，因此不能把紧随释放的擦除优化掉。
  using MemsetFn = void* (*)(void*, int, std::size_t);
  volatile MemsetFn volatile_memset = &std::memset;
  volatile_memset(p, 0, n);
#endif

  // 兜底路径的加固：擦除后经 volatile 读一次，防止"结果未使用"的
  // 死代码消除（§4.2：擦除后 volatile_read 一次防止死代码消除）。
#if !defined(SCL_HAVE_MEMSET_S) && !defined(SCL_HAVE_EXPLICIT_BZERO)
  const volatile std::uint8_t* volatile_check =
      static_cast<const volatile std::uint8_t*>(p);
  (void)volatile_check[0];
#endif
}

}  // namespace sharea
