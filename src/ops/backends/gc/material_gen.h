// ops/backends/gc/material_gen.h —— ReLU-GC 后端的关联物料生成器
// （development-plan.md §6.3-5；§5.1-2 后端层 include crypto 合法）
//
// 物料契约（与 fss 后端的 relu_material_shape 布局一致——消费侧 ReluGcBackend
// 的 ReluLayout 与 relu_fss.cpp 相同结构，仅 key 段语义不同）：
//   [R(n); r(n); A(n); B(n); C(n); gcP0(n×gc_words); gcP1(n×gc_words)]
//   R 一致随机 64-bit；r = [R ≥ 2^63]；A/B/C 逐元素 triple（x·d 乘法）；
//   gcP0/gcP1 = 每元素的 GC 比较物料（garbler/evaluator 两半）。
//
// **GC 比较物料**：与 DCF key 不同，GC 物料是 R/r 值（garbler 持 R 明文，
// evaluator 持 R 的份额——但 GC garbler 需 R 明文构造 α1/α2，evaluator
// 需 w 公开值 eval）。**简化**：GC 物料段存 R/r 的份额（与 fss 的 key 段
// 不同——fss 存 DCF key，gc 存 R/r 份额 + garbler 在线 garble 电路）。
//
// **布局决策**：与 fss relu_material_shape 同形状（5n + 2×n×gc_words），
// gc_words = 2（R 份额 + r 份额 per 元素，每方各一——garbler 持 R/r 明文，
// evaluator 持 R/r 的加法份额的另一半）。**但 GC 在线需 garbler garble
// 电路（R 作 α 构造）——R 的 garbler 半 = R 明文，evaluator 半 = 0（evaluator
// 不知 R，在线经 w = x_u + R 公开后 eval）**。
//
// **最终布局**（与 fss 同 ReluLayout，key 段改 R/r 份额）：
//   [R_share0(n); r_share0(n); A0(n); B0(n); C0(n); R0(n); r0(n)]
//   [R_share1(n); r_share1(n); A1(n); B1(n); C1(n); R1(n); r1(n)]
//   其中 R_share_i + R_share_{1-i} = R（加法份额），r 同理。
//   garbler（party 0）的 key 段 = R0/R1（R 的两半——garbler 重构 R 明文
//   构造 α1/α2）；evaluator（party 1）的 key 段 = R1（evaluator 持 R 的
//   一半份额，在线 w = x_u + R 公开后 eval）。
//   **简化**：garbler 持 R 明文（R0 = R, R1 = 0——两半拼 = R）；
//   evaluator 持 R 份额（R1 = 0, R0 = R 但 R0 在 garbler 段——evaluator
//   不持 R 明文）。**正确语义**：R 是 dealer 随机值，garbler 在线重构 R
//   （两半相加），构造 α1=R+2^63、α2=R，garble 比较电路（w vs α1, w vs α2）；
//   evaluator 持 w 公开值 eval。
//
// gc_words = 2（每元素 R 份额 + r 份额，每方各一——与 fss 的 2 key_words
// 同形状，但语义是 R/r 份额而非 DCF key）。
#ifndef SHAREA_OPS_BACKENDS_GC_MATERIAL_GEN_H_
#define SHAREA_OPS_BACKENDS_GC_MATERIAL_GEN_H_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "crypto/prg/prg.h"
#include "registry/material.h"

namespace sharea::ops::backends {

// GC 物料段字数（每元素：R 份额 + r 份额 = 2 words；每方一段）。
inline constexpr std::size_t kGcMaterialWordsPerElem = 2;

// 生成一对 ReLU-GC 关联物料份额（dealer 式两半；布局见上）。
std::pair<MaterialHandle, MaterialHandle> make_relu_gc_material_pair(
    sharea::crypto::prg::Prg& prg, std::size_t n);

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_GC_MATERIAL_GEN_H_
