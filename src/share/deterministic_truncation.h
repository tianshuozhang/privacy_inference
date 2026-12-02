// share/deterministic_truncation.h —— 确定性截断（edBits 路线，零误差；
// development-plan.md §2.2 "截断路线二选一/M2 edBits 对比后择优"、§6.3-6 本任务）
//
// ============ 路线说明 ============
// 确定性截断 = edBits A2B 提取 x 的位 → 算术右移 s 位（本地）→ B2A 回算。
// - A2B 提取 x 的全部 64 位（Boolean 份额）；
// - 算术右移 s 位：结果位 j = x_{j+s}（j < 64-s），结果位 j = x_63（j ≥ 64-s，
//   符号扩展——补码算术右移 floor(x_signed/2^s)）；本地操作零通信；
// - B2A 回算：右移后 64 位重组为加法份额 = floor(x_signed/2^s)。
//
// **零误差**（确定性，无概率失败）：edBits 位提取精确（每位 1 daBit，c 公开
// 后第 k 位 = x_k ⊕ b，<x_k>_B 精确）；重组精确（Σ 2^k·x_k）。无 wrap 风险
// （不依赖受限域 mask）。与 M1 概率截断的受限域泄露面对比是本任务的价值点。
//
// ============ 符号语义（定点截断 = 算术右移 floor(x_signed / 2^s)）============
// 确定性截断取高 (64-s) 位 = floor(x_unsigned / 2^s)。对补码有符号 x_signed：
// - x_signed ≥ 0（MSB=0）：floor(x_unsigned/2^s) = floor(x_signed/2^s) 正确；
// - x_signed < 0（MSB=1）：floor(x_unsigned/2^s) ≠ floor(x_signed/2^s)。
//   补码负数 x_unsigned = 2^64 + x_signed，floor((2^64+x_signed)/2^s) =
//   2^(64-s) + floor(x_signed/2^s)（x_signed < 0 时 floor 为负，但 2^(64-s)
//   使结果回绕 mod 2^64 = floor(x_signed/2^s) mod 2^64——**算术右移语义**）。
//   即：丢弃低 s 位 = 算术右移（符号位在高 (64-s) 位中保留，MSB 仍为符号）。
//   故确定性截断 == arith_shift_public(x, s)（补码算术右移）——零误差。
//
// ============ 通信量（微基准对比）============
// 确定性截断通信 = A2B（1 轮，n*64 环元素收发）+ B2A（零通信，本地组装）
//   = 1 轮，n*64·8 字节双向 = 512n 字节双向/元素。
// 概率截断通信 = 1 轮，n 环元素收发 = 8n 字节双向/元素。
// 确定性截断通信高 64×（64 位全提取，A2B 是唯一开销）。
//
// ============ 安全性（§2.2 "M2 edBits 对比后择优"核心指标）============
// 确定性截断零泄露：
// - A2B 的 c = x - 2^k·b 公开，但 b 一致随机（daBit），c 的第 k 位 = x_k ⊕ b
//   一致随机——c 不泄露 x_k（零泄露）；
// - 截断只提取高 (64-s) 位（低 s 位不提取，直接清零——不消耗 daBit，不通信），
//   低 s 位从不上信道（零泄露，与概率截断泄露低 s 位对比是核心优势）；
// - B2A 的 c_k = x_k ⊕ b 公开（同 A2B，c_k 一致随机不泄露 x_k）。
// 注：A2B 全 64 位提取时，c 的高位借位泄露（头注 convert.h）——但截断场景
// 低 s 位不提取，高位借位对高 (64-s) 位的 c_k 不影响（每 bit 独立 daBit，
// c_k 只取第 k 位）。如实声明：全量 edBits（级联提取）零泄露面更彻底，M2
// 简化版逐位独立提取的高位借位泄露是已知面（与概率截断受限域泄露对比仍为
// 显著优势——确定性截断低 s 位零泄露 vs 概率截断低 s 位全泄露）。
#ifndef SHAREA_SHARE_DETERMINISTIC_TRUNCATION_H_
#define SHAREA_SHARE_DETERMINISTIC_TRUNCATION_H_

#include <cstddef>
#include <cstdint>

#include "registry/material.h"
#include "runtime/material.h"
#include "runtime/party.h"
#include "share/arithmetic.h"
#include "utils/result.h"

namespace sharea::share {

// 确定性截断（edBits 路线，零误差，development-plan.md §6.3-6）。
//
// 输入：AdditiveShare<Z64, Plain>（n 个 64-bit 环元素份额）；
// 截断量 s（公开）；party + pool（daBit 物料经 MaterialPool）。
// 输出：Result<AdditiveShare<Z64, Plain>>——零误差等于明文算术右移
//   floor(x_signed / 2^s)（含负数定点域，符号语义见头注）。
// 通信：1 轮（仅 A2B；B2A 零通信），n*64 环元素收发（通信量见头注微基准）。
// 物料：daBit（dabit_material_type()），n*64 个（仅 A2B；B2A 零物料）。
[[nodiscard]] Result<AdditiveShare<Z64, Plain>> deterministic_trunc_share(
    const AdditiveShare<Z64, Plain>& in, unsigned s, Party& party,
    MaterialPool& pool);

}  // namespace sharea::share

#endif  // SHAREA_SHARE_DETERMINISTIC_TRUNCATION_H_
