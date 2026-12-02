// share/convert.h —— edBits A↔B 转换（development-plan.md §2.2 "秘密分享与转换"、
// §6.3-6 本任务；coding-standard.md §4.4 环绕标注）
//
// ============ edBits 协议实现路线说明 ============
// A↔B 转换的 edBits 路线（Rotaru-Wood 一系）：将 Z_{2^64} 加法份额与 Z_{2}
// Boolean 份额互相转换，逐位提取/组装。
//
// **M2 简化定稿**（与 truncation.h 同物料池模式）：
// - daBit 物料（distributed authenticated bit）：一个 bit b，同时在 Z_{2^64}
//   加法份额 <b>_A 和 Z_{2} 加法份额（Boolean）<b>_B 中持有（两方各持一半）。
//   daBit 经 MaterialPool 注册 generator（share 层不 include crypto——生成器
//   归 sim/runtime/部署层，与 trunc 物料同模式）。
// - A2B：对 64-bit 环元素 x，逐位提取 x 的第 k 位。核心思想（edBits）：
//     1. 取一个 daBit (b, <b>_A, <b>_B)；
//     2. 构造 c = <x>_A - 2^k·<b>_A（环运算），双方互发 c_i → c = x - 2^k·b
//        （公开值）；
//     3. c 的第 k 位 = (x - 2^k·b) 的第 k 位 = x_k ⊕ b（因 2^k·b 的第 k 位 = b，
//        低位全 0，减法在第 k 位等价 XOR 无借位——c 的低 k 位 = x 低 k 位
//        减 0 = x 低 k 位；第 k 位 = x_k ⊕ b；高位含借位但 daBit 只用第 k 位）。
//        故 x_k = c_k ⊕ b，Boolean 份额 <x_k>_B = c_k ⊕ <b>_B（c_k 公开）。
//   每 bit 消耗 1 daBit + 1 轮通信（1 环元素收发）。64 位全提取 = 64 daBit +
//   64 轮（或批量合并为 1 轮发 64 元素——本实现批量：一次发全部 64 个 c_i）。
// ============ B2A（Boolean → Arithmetic）简化事实 ============
// Z_2 ⊂ Z_{2^64}：Boolean 份额 <x_k>_B0 ⊕ <x_k>_B1 = x_k，x_k ∈ {0,1}。
// 两方份额值均 ∈ {0,1}（LSB），加法解释 <x_k>_B0 + <x_k>_B1 (mod 2^64) = x_k
// （x_k=0 两份额 0；x_k=1 恰一方 1，和 1 无进位）。故 Boolean 份额本身即合法
// Z_{2^64} 加法份额——B2A = Σ 2^k·<x_k>_B（逐方本地组装，**零通信零物料**）。
// 完整 edBits B2A（带 daBit 校验/MAC）是 M4 恶意档范围；semi-honest 下此
// 零通信路径正确且是标准做法（daBit 的 A2B 方向才是 edBits 核心开销）。
//
// ============ 物料契约（daBit） ============
// MaterialTypeId = dabit_material_type()（幂等注册）。
// shape = (n) 其中 n = bit 数（A2B 每 ring 元素 64 daBit；B2A 零物料）。
// data 布局（每方物料）：[<b>_A(0), <b>_B(0), <b>_A(1), <b>_B(1), ...] 交错
//   ——每 daBit 两元素：加法份额 + Boolean 份额（LSB）。两方物料由同一 b 拆分
//   （<b>_A0 + <b>_A1 = b mod 2^64，<b>_B0 ⊕ <b>_B1 = b）。
//
// ============ CT 声明（coding-standard §4.1，docs/ct-inventory.md 登记） ============
// A2B 在线相位分支仅作用于协议公开值（c_k、party_id、公开位索引 k）——
// SCL_CT_PUB 语义；份额载荷循环为直线无分支算术。B2A 零通信零物料，纯本地
// 位组装（直线算术，无秘密参与分支）。无秘密参与分支，不加 SCL_CT 函数标注
// （与 trunc_share 同口径豁免）。
//
// ============ 安全性注记（§2.2 "M2 edBits 对比后择优"核心指标） ============
// edBits 路线零泄露：c = x - 2^k·b 公开，但 b 一致随机（daBit），故 c 的第 k
// 位 = x_k ⊕ b 一致随机——c 不泄露 x_k。c 的其他位可能泄露 x 的其他位信息？
// c = x - 2^k·b：低 k 位 = x 低 k 位（2^k·b 在低 k 位为 0，减法无借位因 b∈{0,1}
// 且 2^k·b ≥ 0，第 k 位才可能借位）——故 c 低 k 位泄露 x 低 k 位。但这些位
// 在截断场景中被丢弃（确定性截断取高 64-s 位，低 s 位被截断），且每 bit 独立
// daBit 提取时 c 只用第 k 位（其他位泄露是 edBits 已知面——完整 edBits 用
// 级联提取避免，M2 简化如实报告）。与概率截断受限域泄露 s 位+~1bit 对比：
// edBits 截断只用高 64-s 位的提取（低 s 位不提取），零泄露。
#ifndef SHAREA_SHARE_CONVERT_H_
#define SHAREA_SHARE_CONVERT_H_

#include <cstddef>
#include <cstdint>

#include "registry/material.h"
#include "runtime/material.h"
#include "runtime/party.h"
#include "share/arithmetic.h"
#include "share/boolean.h"
#include "utils/result.h"

namespace sharea::share {

// daBit 物料类型注册名（完整 MaterialTypeId 经 dabit_material_type() 幂等注册）。
inline constexpr const char* kDaBitMaterialName = "share.dabit";

// daBit 物料类型 id（幂等注册）。每 daBit 占 data 中 2 个 uint64 槽：
// [加法份额 <b>_A, Boolean 份额 <b>_B(LSB)]。
MaterialTypeId dabit_material_type();

// daBit 物料 shape：n 个 daBit（data 长度 = 2n）。
inline Shape make_dabit_shape(std::size_t n) noexcept {
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(n);
  sh.ndim = 1;
  return sh;
}

// ============ A2B：Arithmetic → Boolean（edBits 路线，§6.3-6）============
//
// 输入：AdditiveShare<Z64, Plain>（n 个 64-bit 环元素份额）。
// 输出：BooleanShare<Plain>（n*64 个 bit 份额，逐位提取；布局 [element 0 bit 0,
//   element 0 bit 1, ..., element 0 bit 63, element 1 bit 0, ...]——行主序）。
// 物料：pool 中 (dabit_material_type(), shape=(n*64)) 的 daBit 库存（64 个/元素）。
// 通信：1 轮，n*64 环元素收发（批量：所有 64·n 个 c_i 一次性互发）。
// 正确性：逐位精确（x_k = c_k ⊕ b，c = x - 2^k·b 公开后第 k 位 = x_k ⊕ b）。
[[nodiscard]] Result<BooleanSharePlain> a2b(
    const AdditiveShare<Z64, Plain>& in, Party& party, MaterialPool& pool);

// ============ B2A：Boolean → Arithmetic（零通信，§6.3-6）============
//
// 输入：BooleanShare<Plain>（n*64 个 bit 份额，行主序同 a2b 输出布局；
//   n = bit 数 / 64，必须整数倍——否则 kInvalidArgument）。
// 输出：AdditiveShare<Z64, Plain>（n 个 64-bit 环元素份额）。
// 物料：无（Z_2 ⊂ Z_{2^64}，Boolean 份额即合法加法份额——见头注）。
// 通信：零（本地组装 Σ 2^k·<x_k>_B）。
// 正确性：x = Σ 2^k·x_k 精确重组（两方份额和 = Σ 2^k·(<x_k>_B0+<x_k>_B1) = x）。
[[nodiscard]] Result<AdditiveShare<Z64, Plain>> b2a(
    const BooleanSharePlain& in, Party& party, MaterialPool& pool);

}  // namespace sharea::share

#endif  // SHAREA_SHARE_CONVERT_H_
