// ops/backends/fss/material_gen.cpp —— ReLU 关联物料生成实现（DCF key 对 + triple）
// （development-plan.md §6.1-7；契约见 material_gen.h / share/triple.h / relu_fss.h）
#include "ops/backends/fss/material_gen.h"

#include <cstdlib>
#include <cstring>
#include <utility>

#include "crypto/fss/dcf.h"
#include "share/triple.h"
#include "utils/secure_wipe.h"

namespace sharea::ops::backends {

std::pair<MaterialHandle, MaterialHandle> make_relu_material_pair(
    sharea::crypto::prg::Prg& prg, std::size_t n) {
  // 布局契约（share/triple.h relu_material_shape + relu_fss.cpp ReluLayout 镜像）。
  const std::size_t key_words = sharea::crypto::fss::dcf_key_words();
  const std::size_t total = 5 * n + 2 * (n * 2 * key_words);

  // R 一致随机 + wrap 位 r = [R ≥ 2^63]。
  SecretVec r(n), t(n);
  prg.fill(r.data(), n);
  for (std::size_t i = 0; i < n; ++i) {
    t[i] = r[i] >> 63;
  }

  // x·d 用 triple（逐元素）。
  SecretVec a(n), b(n);
  prg.fill(a.data(), n);
  prg.fill(b.data(), n);
  SecretVec c(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘法（Beaver C），有意环绕。
    c[i] = a[i] * b[i];
  }

  SecretVec k0(total, 0), k1(total, 0);
  const std::size_t base_rand = 0;
  const std::size_t base_t = n;
  const std::size_t base_a = 2 * n;
  const std::size_t base_b = 3 * n;
  const std::size_t base_c = 4 * n;
  const std::size_t base_k0 = 5 * n;
  const std::size_t base_k1 = 5 * n + n * 2 * key_words;

  // R/r/A/B/C 逐段份额化（dealer 份额：mask / 值−mask）。
  {
    SecretVec mask(n);
    prg.fill(mask.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环减法（份额化），有意环绕。
      k0[base_rand + i] = mask[i];
      k1[base_rand + i] = r[i] - mask[i];
    }
    prg.fill(mask.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      // r ∈ {0,1} 的份额化（两半之和 ∈ {0,1}）。
      // SCL_WRAPAROUND: 环减法，有意环绕。
      k0[base_t + i] = mask[i];
      k1[base_t + i] = t[i] - mask[i];
    }
    prg.fill(mask.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环减法，有意环绕。
      k0[base_a + i] = mask[i];
      k1[base_a + i] = a[i] - mask[i];
    }
    prg.fill(mask.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环减法，有意环绕。
      k0[base_b + i] = mask[i];
      k1[base_b + i] = b[i] - mask[i];
    }
    prg.fill(mask.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环减法，有意环绕。
      k0[base_c + i] = mask[i];
      k1[base_c + i] = c[i] - mask[i];
    }
  }

  // DCF key 对：每元素 2 个（α1 = R+2^63 mod 2^64、α2 = R，Δ=1——relu_fss.h
  // 协议：d = [w<α1] − [w<α2] + r，4 象限证明见该头注）。
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: R+2^63 越环回绕即 α1 语义（模 2^64），有意环绕。
    const std::uint64_t alpha1 = r[i] + (std::uint64_t(1) << 63);
    const std::uint64_t alpha2 = r[i];
    sharea::crypto::fss::DcfKey ka0, ka1, kb0, kb1;
    // Gen 失败是环境级错误（dcf_gen 只可能失败于内存分配——std::bad_alloc
    // 在 -fno-exceptions 下 abort）：失败即终止，无合法续行。
    Status s1 = sharea::crypto::fss::dcf_gen(alpha1, std::uint64_t(1), prg, &ka0, &ka1);
    if (s1.is_err()) {
      std::abort();
    }
    Status s2 = sharea::crypto::fss::dcf_gen(alpha2, std::uint64_t(1), prg, &kb0, &kb1);
    if (s2.is_err()) {
      std::abort();
    }
    // 两方 key 段（每元素连续 2 个 key：[α1 的本方 key; α2 的本方 key]）。
    const std::size_t g0 = base_k0 + i * 2 * key_words;
    const std::size_t g1 = base_k1 + i * 2 * key_words;
    std::memcpy(&k0[g0], ka0.words().data(), key_words * sizeof(std::uint64_t));
    std::memcpy(&k0[g0 + key_words], kb0.words().data(), key_words * sizeof(std::uint64_t));
    std::memcpy(&k1[g1], ka1.words().data(), key_words * sizeof(std::uint64_t));
    std::memcpy(&k1[g1 + key_words], kb1.words().data(), key_words * sizeof(std::uint64_t));
  }

  MaterialHandle h0, h1;
  h0.shape = sharea::share::relu_material_shape(n, key_words);
  h1.shape = h0.shape;
  h0.data = std::move(k0);
  h1.data = std::move(k1);
  return {std::move(h0), std::move(h1)};
}

}  // namespace sharea::ops::backends
