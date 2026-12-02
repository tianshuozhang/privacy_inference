// share/triple.h —— Beaver 三元组物料的份额层契约（development-plan.md §6.1-7；
// 任务书"triple 物料机制"——matmul/relu 两后端复用；coding-standard.md §4.2）
//
// ============ 物料契约（两后端共享；池化物料，triple_material_type()） ============
// 一份三元组物料（shape=(n,), ndim=1）承载一组**逐元素独立**标量三元组的
// 加法份额：
//   data = [<A>_本方(n); <B>_本方(n); <C>_本方(n)]（3n 个 uint64 连排）
// 满足：两方物料对应位置之和（模 2^64）= (A, B, C)，且 **C = A·B（逐元素）**、
// A/B 一致随机。
// Beaver 乘法语义（份额层代数）：z = x·y 的份额经 (a,b,c) 重整：
//   e = x−a、f = y−b（公开）；<z>_i = <c>_i + e·<y>_i + f·<x>_i − i·e·f
//   （i = party_id；两份之和 = c + e·y + f·x − e·f = x·y ✓）。
// 矩阵版（matmul 后端，triple_matmul_shape）：A: M×K、B: K×N、C = A·B（矩阵积
// 语义），单份 [A(MK); B(KN); C(MN)]（行主序）——后端头注协议。
//
// **生成方归属（M1-6.1-7 依赖决策）**：本头只有纯数据契约（shape/布局/type id），
// **生成器（需要 Prg/dcf_gen）放 ops/backends/<proto>/material_gen.{h,cpp}**
// （后端层 include crypto 合法，§5.1-2；share/ 禁 crypto/* 是 check-deps
// 规则 2 的字面规则——物料生成归后端层，share 层只留消费契约）。
// dealer 语义：生成器返回两半（P0 半/P1 半），调用方（sim/部署）分别入两方池。
// M2 计划（任务书如实声明）：ot 后端的 triple 生成器替换为 IKNP-based 交互式
// 生成（"ot" 后端名的完整语义——CrypTFlow2），**本契约与在线协议均不变**。
//
// 依赖方向（§5.1）：share 层零 crypto（check-deps 规则 2）——本头只 include
// registry/utils。
#ifndef SHAREA_SHARE_TRIPLE_H_
#define SHAREA_SHARE_TRIPLE_H_

#include <cstddef>
#include <cstdint>

#include "registry/material.h"

namespace sharea::share {

// 三元组物料类型注册名（池化物料；s 不入名：triple 是环份额、无 s 相关
// 随机域——区别于 trunc 物料）。
inline constexpr const char* kTripleMaterialName = "share.beaver.triple";

// 三元组物料类型 id（幂等注册）。
MaterialTypeId triple_material_type();

// 逐元素 triple 物料 shape（ndim=1，n 组标量 triple；布局 3n words）。
inline Shape triple_shape(std::size_t n) noexcept {
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(n);
  sh.ndim = 1;
  return sh;
}

// 矩阵 triple 物料 shape（单份承载 [A(MK); B(KN); C(MN)]，3 段行主序布局）。
inline Shape triple_matmul_shape(std::uint32_t m, std::uint32_t k,
                                 std::uint32_t n) noexcept {
  Shape sh;
  // words 总数 = MK + KN + MN（uint32 上限内：真实模型远小于 2^32）。
  const std::uint64_t words = static_cast<std::uint64_t>(m) * k +
                              static_cast<std::uint64_t>(k) * n +
                              static_cast<std::uint64_t>(m) * n;
  sh.dims[0] = static_cast<std::uint32_t>(words);
  sh.ndim = 1;
  return sh;
}

// ReLU 组合物料 shape（ops/backends/fss/relu_fss.h 协议的池化物料；
// 生成器：ops/backends/fss/material_gen.h 的 make_relu_material_pair）。
// 布局契约（消费侧镜像见 relu_fss.cpp 的 ReluLayout）：
//   [R(n); r(n); A(n); B(n); C(n); keyP0(n×2key_words); keyP1(n×2key_words)]
// 语义：R 一致随机 64-bit；r = [R ≥ 2^63]（wrap 位）；(A,B,C) 逐元素 triple
// （x·d 乘法）；keyP0/keyP1 = 每元素 2 个 DCF key（α1 = R+2^63 mod 2^64、
// α2 = R，Δ=1——relu_fss.h 协议）。
inline Shape relu_material_shape(std::size_t n, std::size_t dcf_key_words) noexcept {
  Shape sh;
  const std::uint64_t words = 5 * static_cast<std::uint64_t>(n) +
                              2 * (static_cast<std::uint64_t>(n) * 2 * dcf_key_words);
  sh.dims[0] = static_cast<std::uint32_t>(words);
  sh.ndim = 1;
  return sh;
}

}  // namespace sharea::share

#endif  // SHAREA_SHARE_TRIPLE_H_
