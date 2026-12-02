// ops/backends/ot/material_gen.h —— Beaver 三元组物料生成器（ot 后端的物料源）
// （development-plan.md §6.1-7、§5.1-2 后端层 include crypto 合法）
//
// ============ 依赖归属决策（M1-6.1-7，报告声明） ============
// 物料生成器（需要 Prg）放 ops/backends/ot/（后端层）：share/ 禁 crypto/*
// （check-deps 规则 2 字面规则）；"ot 后端的物料从哪来"语义归属 ot 后端。
// 生成器为 dealer 式（返回两半，调用方分别入两方池）——双方一致 triple 的
// 生成必然 dealer/交互式（双方独立 PRG 无法生成一致秘密 A），M2 替换为
// IKNP-based 交互式生成（本接口/在线协议/物料布局三不变——"ot" 后端名
// 完整语义的落地路径）。
#ifndef SHAREA_OPS_BACKENDS_OT_MATERIAL_GEN_H_
#define SHAREA_OPS_BACKENDS_OT_MATERIAL_GEN_H_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "crypto/prg/prg.h"
#include "registry/material.h"
#include "utils/secure_wipe.h"

namespace sharea::ops::backends {

// 生成一对逐元素 triple 物料份额（契约见 share/triple.h；dealer 式两半）。
// n：标量 triple 组数。
std::pair<MaterialHandle, MaterialHandle> make_triple_pair(
    sharea::crypto::prg::Prg& prg, std::size_t n);

// 生成一对矩阵 triple 物料份额（C = A·B 矩阵积；[A(MK); B(KN); C(MN)] 行主序）。
std::pair<MaterialHandle, MaterialHandle> make_triple_matmul(
    sharea::crypto::prg::Prg& prg, std::uint32_t m, std::uint32_t k, std::uint32_t n);

// 生成一对 Embedding r-mask 物料份额（M3-6.4-1；契约见 embedding_ot.h——
// shape=(rows,)，data = <λ>_本方（λ = one-hot(r)，r ∈ [0, rows) 近似均匀
// 采样（测试域声明）；**每份一次性**——重用即泄漏）。dealer 式两半。
std::pair<MaterialHandle, MaterialHandle> make_embedding_material_pair(
    sharea::crypto::prg::Prg& prg, std::uint32_t rows);

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_MATERIAL_GEN_H_
