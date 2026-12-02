// ops/backends/poly/material_gen.cpp —— 乘法三元组链物料生成实现
// （development-plan.md §6.4-2；契约见 poly2.h；归属决策见 material_gen.h）
#include "ops/backends/poly/material_gen.h"

#include <utility>

#include "ops/backends/poly/poly2.h"  // poly2_material_shape（物料 shape 契约）

namespace sharea::ops::backends {

namespace {

// 份额化追加（dealer 视角：随机值 -> 两半追加；<v>_0 = mask、<v>_1 = v − mask；
// 与 ot/material_gen.cpp 同模式——poly 侧自有副本，不跨后端目录 include 实现细节）。
void share_split_append(sharea::crypto::prg::Prg& prg, const std::uint64_t* v,
                        std::size_t n, SecretVec& out0, SecretVec& out1) {
  SecretVec mask(n);
  prg.fill(mask.data(), n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环减法（份额化），有意环绕（development-plan §2.1）。
    out0.push_back(mask[i]);
    out1.push_back(v[i] - mask[i]);
  }
}

MaterialHandle make_handle(const Shape& shape, SecretVec&& data) {
  MaterialHandle h;
  h.shape = shape;
  h.data = std::move(data);
  return h;
}

}  // namespace

std::pair<MaterialHandle, MaterialHandle> make_poly2_material_pair(
    sharea::crypto::prg::Prg& prg, std::size_t n) {
  // A1/B1/B2 明文（SecretVec：dealer 视角的随机秘密，出函数前全部份额化——
  // 7 段物料是 {A1,B1,B2} 及其确定函数，共享同一组底层随机）。
  SecretVec a1(n), b1(n), b2(n);
  prg.fill(a1.data(), n);
  prg.fill(b1.data(), n);
  prg.fill(b2.data(), n);

  // 关联段（dealer 明文域的确定函数；SCL_WRAPAROUND: 环乘法，有意环绕）：
  SecretVec c1(n), d(n), e(n), c2(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘法（关联约束 C1/D/E/C2'），有意环绕。
    c1[i] = a1[i] * b1[i];   // C1 = A1·B1
    d[i] = b1[i] * b2[i];    // D  = B1·B2
    e[i] = a1[i] * b2[i];    // E  = A1·B2
    c2[i] = c1[i] * b2[i];   // C2'= C1·B2 = A1·B1·B2（生成侧关联约束）
  }

  // 布局契约 [A1; B1; C1; B2; D; E; C2']（poly2.h 的 Poly2Layout 镜像）。
  SecretVec out0, out1;
  out0.reserve(7 * n);
  out1.reserve(7 * n);
  share_split_append(prg, a1.data(), n, out0, out1);
  share_split_append(prg, b1.data(), n, out0, out1);
  share_split_append(prg, c1.data(), n, out0, out1);
  share_split_append(prg, b2.data(), n, out0, out1);
  share_split_append(prg, d.data(), n, out0, out1);
  share_split_append(prg, e.data(), n, out0, out1);
  share_split_append(prg, c2.data(), n, out0, out1);

  return {make_handle(poly2_material_shape(n), std::move(out0)),
          make_handle(poly2_material_shape(n), std::move(out1))};
}

}  // namespace sharea::ops::backends
