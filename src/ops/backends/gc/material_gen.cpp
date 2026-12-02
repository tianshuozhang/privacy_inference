// ops/backends/gc/material_gen.cpp —— ReLU-GC 关联物料生成实现
// （development-plan.md §6.3-5；契约见 material_gen.h / share/triple.h）
//
// 布局（与 fss relu_material_shape 同形状，key 段改 R/r 份额）：
//   [R_share(n); r_share(n); A(n); B(n); C(n); gcP0(n×2); gcP1(n×2)]
//   R 一致随机；r = [R ≥ 2^63]；A/B/C 逐元素 triple；
//   gcP0/gcP1 = 每元素 R/r 份额（garbler 段 gcP0 = R/r 明文，evaluator 段
//   gcP1 = 0——garbler 重构 R 明文，evaluator 不持 R 明文）。
//   **注**：gc_words = 2（R_share + r_share per 元素）。
#include "ops/backends/gc/material_gen.h"

#include <cstdlib>
#include <cstring>
#include <utility>

#include "share/triple.h"
#include "utils/secure_wipe.h"

namespace sharea::ops::backends {

std::pair<MaterialHandle, MaterialHandle> make_relu_gc_material_pair(
    sharea::crypto::prg::Prg& prg, std::size_t n) {
  // gc_words = 2（R_share + r_share）。
  const std::size_t gc_words = kGcMaterialWordsPerElem;
  const std::size_t total = 5 * n + 2 * (n * gc_words);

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
  const std::size_t base_gc0 = 5 * n;
  const std::size_t base_gc1 = 5 * n + n * gc_words;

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

  // GC 物料段：每元素 R 份额 + r 份额。
  //   garbler（P0）段 gcP0：R 明文 + r 明文（garbler 重构 R 构造 α）。
  //   evaluator（P1）段 gcP1：0 + 0（evaluator 不持 R 明文——在线 w 公开后 eval）。
  //   **注**：R/r 的份额已在 base_rand/base_t 段（R_share0/1, r_share0/1），
  //   gc 段额外存"garbler 重构用的 R/r 明文"——garbler 在线从 base_rand 段
  //   两半相加重构 R（R = R_share0 + R_share1，但 garbler 只持自己的半——
  //   需 evaluator 在线传另一半？不，dealer 物料两半分别在两方池——
  //   garbler 持 k0（含 R_share0=mask），evaluator 持 k1（含 R_share1=r-mask）。
  //   **garbler 重构 R**：garbler 不知 R_share1（在 evaluator 段）——
  //   需 evaluator 传 R_share1 给 garbler？那 R 公开给双方。
  //   **正确语义**：R 是掩码值，w = x_u + R 公开（R 不直接公开——w 公开，
  //   R 隐藏在 w 中）。garbler 需 R 明文构造 α1=R+2^63、α2=R——garbler
  //   需 R 的完整值。
  //   **方案 A**：garbler 持 R 明文（gcP0 段 = R, r），evaluator 持 0
  //   （gcP1 = 0,0）——R 只 garbler 知，evaluator 不知 R 但知 w（在线公开）。
  //     但 base_rand 段 R 是份额化的（两半）——garbler 只持半。
  //   **方案 B（本实现）**：gc 段直接存 R/r 明文的 garbler 副本（不份额化）；
  //     base_rand/base_t 段的 R/r 份额用于"在线 w = x_u + R"时双方各持
  //     R 的份额（w = x_share0 + R_share0 + x_share1 + R_share1 = x_u + R）。
  //     garbler 从 gc 段取 R 明文（构造 α）；evaluator 从 gc 段取 0（不知 R，
  //     在线收 w 后 eval）。
  //   gcP0[i] = R[i]（明文），gcP0[n+i] = r[i]（明文）；
  //   gcP1[i] = 0，gcP1[n+i] = 0。
  for (std::size_t i = 0; i < n; ++i) {
    k0[base_gc0 + i * gc_words + 0] = r[i];  // R 明文（garbler）
    k0[base_gc0 + i * gc_words + 1] = t[i];  // r 明文（garbler）
    k1[base_gc1 + i * gc_words + 0] = 0;     // evaluator 不持 R
    k1[base_gc1 + i * gc_words + 1] = 0;     // evaluator 不持 r
  }

  MaterialHandle h0, h1;
  // GC 物料 shape（与 fss relu_material_shape 不同——GC 的 key 段是
  // R/r 份额，非 2 个 DCF key；layout = 5n + 2*(n*gc_words) = 9n）。
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(total);  // 9n
  sh.ndim = 1;
  h0.shape = sh;
  h1.shape = sh;
  h0.data = std::move(k0);
  h1.data = std::move(k1);
  return {std::move(h0), std::move(h1)};
}

}  // namespace sharea::ops::backends
