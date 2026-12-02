// ops/backends/fss/material_gen.h —— ReLU-FSS 后端的关联物料生成器
// （development-plan.md §6.1-7、§5.1-2 后端层 include crypto 合法）
//
// 物料契约（share/triple.h 的 relu_material_shape 布局 + relu_fss.h 协议）：
//   [R(n); r(n); A(n); B(n); C(n); keyP0(n×2key_words); keyP1(n×2key_words)]
//   R 一致随机 64-bit；r = [R ≥ 2^63]；A/B/C 逐元素 triple（x·d 乘法）；
//   每元素 2 个 DCF key（α1 = R+2^63 mod 2^64、α2 = R，Δ=1）。
//
// 归属决策：fss 后端的物料生成放 fss 后端层（DCF key 的 α 与 R 的关联语义
// 归属 relu_fss 协议）；dealer 式返回两半（调用方分别入两方池）。
// 物料分类决策（任务书"物料分类"）：DCF key 与 triple 同为池化物料
// （"per-调用消耗、可预生成任意份"），且 **α/key/R/r/triple 的一致性关联**
// 要求整份物料一次 acquire 原子取得（分开池化会跨物料错配）——DCF key 经
// MaterialPool 池化（非任务书设想的"offline 直调 dcf_gen 经实例状态持有"：
// per-instance 持有会破坏"online 可重复调用、每次消耗一份物料"的后端语义）。
#ifndef SHAREA_OPS_BACKENDS_FSS_MATERIAL_GEN_H_
#define SHAREA_OPS_BACKENDS_FSS_MATERIAL_GEN_H_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "crypto/prg/prg.h"
#include "registry/material.h"

namespace sharea::ops::backends {

// 生成一对 ReLU 关联物料份额（dealer 式两半；布局见上）。
std::pair<MaterialHandle, MaterialHandle> make_relu_material_pair(
    sharea::crypto::prg::Prg& prg, std::size_t n);

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_FSS_MATERIAL_GEN_H_
