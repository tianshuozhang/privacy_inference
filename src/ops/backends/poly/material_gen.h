// ops/backends/poly/material_gen.h —— 乘法三元组链物料生成器（poly 后端的物料源）
// （development-plan.md §6.4-2；契约见 poly2.h 头注"poly2 物料契约"）
//
// ============ 依赖归属决策（沿 M1-6.1-7 material_gen 模式） ============
// 物料生成器（需要 Prg）放 ops/backends/poly/（后端层）：share/ 禁 crypto/*
// （check-deps 规则 2 字面规则）；"poly 后端的物料从哪来"语义归属 poly 后端。
// 生成器为 dealer 式（返回两半，调用方——sim/部署侧——分别入两方池）：
// 双方一致关联物料（7 段共享随机 {A1,B1,B2} 的确定函数）的生成必然
// dealer/交互式（与 Beaver triple 的 make_triple_pair 同理）。
#ifndef SHAREA_OPS_BACKENDS_POLY_MATERIAL_GEN_H_
#define SHAREA_OPS_BACKENDS_POLY_MATERIAL_GEN_H_

#include <cstddef>
#include <utility>

#include "crypto/prg/prg.h"
#include "registry/material.h"

namespace sharea::ops::backends {

// 生成一对 poly2 关联物料份额（契约见 poly2.h；dealer 式两半）。
// n：元素数（7 段各 n：单项式基 {A1, B1, C1=A1B1, B2, D=B1B2, E=A1B2,
// C2'=A1B1B2} 的份额）。约束满足性：7 段共享同一组 {A1,B1,B2} 一致随机，
// 关联段为生成侧明文域可算的确定函数——链式依赖在三元组侧消解。
std::pair<MaterialHandle, MaterialHandle> make_poly2_material_pair(
    sharea::crypto::prg::Prg& prg, std::size_t n);

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_POLY_MATERIAL_GEN_H_
