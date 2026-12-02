// share/truncation.h —— 概率截断协议（development-plan.md §2.2 二选一定稿、§6.1-5）
//
// ============ 截断路线定稿（主文档 §2.2 "M1 期间定稿"，决策记录 PROGRESS.md） ============
// 结论：**概率截断 + 显式修正**（Bicoptor/Grotto 系），受限域 mask 物料。
// 对比分析（概率截断+显式修正 vs 确定性 edBits）：
// 1. 通信/轮数：概率截断在线 1 轮、每元素 1 环元素（c_i 互发）；edBits 需 A2B
//    位分解链（≥ 64/s 次位级转换 + 位重组），在线轮数与通信均高一个量级；
// 2. 正确性：朴素全环 mask 概率截断的 wrap 失败率为 |x|/2^63（catastrophic
//    误差 ±2^(64-s)，非任务所述的可容忍率）；**受限域 ρ 物料 + 在线公开
//    MSB 感知修正**后在 headroom 域内**零误差精确**（P6 正确性先行满足）；
// 3. 与 FSS DReLU 组合性：Pika/SIGMA 系即概率截断路线，与 6.1-6 DCF 共用
//    MaterialPool/Channel 通道；edBits 需 M2 的 convert 物料体系作前置依赖；
// 4. 实现复杂度：在线相位 = 环加 + 1 次收发 + 公开移位 + 环减，无比较协议。
// M2 §6.3-6 将补 edBits 确定性路线，两路线微基准对比（含本路线泄露面的
// 实证评估，见下"安全性注记"）。
//
// ============ 协议（在线 1 轮，经 IChannel） ============
// 物料（经 MaterialPool，type = trunc_material_type(s)）：每元素一致随机
//   ρ ∈ [-2^(62-s), 2^(62-s))（**受限域**，双方各自持有加法份额 <ρ>_i）。
// 输入：x 的加法份额（|x_signed| < 2^62，1 bit headroom 域，见正确性注记）。
// 在线：
//   1. c_i = <x>_i + 2^s·<ρ>_i（环运算）；双方互发 c_i；
//   2. c = c_0 + c_1 = x + 2^s·ρ（模 2^64）——协议设计公开值（双方各持
//      一半，互发后双方均知全量 c）；
//   3. ĉ = arith_shift_public(c, s)（MSB 感知算术右移，公开值分支）；
//   4. 输出份额：<y>_0 = ĉ − <ρ>_0，<y>_1 = −<ρ>_1。
//
// ============ 正确性注记（正确性定义） ============
// 记 x_signed = x 的补码有符号值（|x_signed| < 2^62），x̄ = floor(x_signed/2^s)
// （定点截断语义 = 明文算术右移）。真和 T = x_signed + 2^s·ρ_signed：
// |T| ≤ |x_signed| + 2^s·2^(62-s) < 2^62 + 2^62 = 2^63 —— T 不越过有符号
// 边界，c 的有符号解释 = T，故
//   ĉ = floor(T/2^s) = floor((x_signed + 2^s·ρ_signed)/2^s) = x̄ + ρ_signed
// （2^s·ρ 是 2^s 的整数倍，无舍入项），于是
//   <y>_0 + <y>_1 = ĉ − ρ = x̄  —— **精确等于明文算术右移**。
// 适用域（正确性边界，文档化）：
//   - |x_signed| < 2^62（1 bit headroom）：精确（含负数定点值）；
//   - |x_signed| ≥ 2^62：T 可越过 ±2^63，误差 ±2^(64-s) 环单位（回绕语义），
//     发生率 ~|x|/2^63。调用方必须保证 headroom（quantize 工具强制入口检查）。
//
// ============ 安全性注记（如实声明，M2 实证评估） ============
// c = x + 2^s·ρ 公开。因 ρ ≡ 0 (mod 2^s)（受限域 mask 的精确性代价）：
//   - c mod 2^s = x mod 2^s：泄露 x 的低 s 位（被截断丢弃的位）；
//   - c 将 x̄ 限制在 2^(63-s) 宽窗口内（~1 bit 信息）。
// 相对全环 mask 的完美隐藏有界偏离；M2 edBits 路线（零泄露）与本路线
// 按 §6.3-6 对比后择优。
//
// CT 声明（coding-standard §4.1，docs/ct-inventory.md 已登记）：
// 在线相位全部分支仅作用于协议公开值（c、party_id、公开参数 s/n）——
// SCL_CT_PUB 语义；份额载荷循环为直线无分支算术。无秘密参与分支，
// 不加 SCL_CT 函数标注（加注反而误导审计方向）。
#ifndef SHAREA_SHARE_TRUNCATION_H_
#define SHAREA_SHARE_TRUNCATION_H_

#include <cstddef>
#include <cstdint>

#include "registry/material.h"
#include "runtime/material.h"
#include "runtime/party.h"
#include "share/arithmetic.h"
#include "utils/result.h"

namespace sharea::share {

// 截断物料类型注册名前缀（完整名含 s："<前缀>.s<值>"——物料随机域依赖 s，
// 不同 s 不同类型；trunc_material_type(s) 幂等注册并返回 id）。
inline constexpr const char* kTruncPairMaterialName = "share.trunc.pair";

// 截断物料类型 id（幂等注册：同名返回既有 id，registry/material.h 契约）。
// 上层（sim/runtime 初始化）用同一 id 向 LocalMaterialSource 注册 generator
// 或直接向 MaterialPool put 预生成物料。
MaterialTypeId trunc_material_type(unsigned s);

// 物料契约（generator 必须满足；参考 generator 见 tests/share_test.cc
// make_trunc_pair_material——share 层不定义生成，随机性经 MaterialPool
// 类型擦除获得，主文档 §5.1-4）：
//   - data[i] = <ρ>_本方，i ∈ [0, n)（shape = (n)，ndim=1）；
//   - ρ 一致随机于 [-2^(62-s), 2^(62-s))（uniformity 是掩盖安全性来源）；
//   - 两方物料由同一 ρ 拆分（<ρ>_0 + <ρ>_1 = ρ，离线阶段上层负责一致化）；
//   - s ∈ [0, 62]（s > 62 受限域无意义，拒绝）。

// 算术右移（公开值专用）：低 s 位丢弃，高 s 位补 MSB（符号位）。
// 输入 x 必须是协议公开值（c = x + 2^s·ρ 互发后的全量）——禁止传秘密份额
// （秘密的符号位提取是 DCF 协议的活，6.1-6）。
// SCL_CT_PUB: 本函数分支仅依赖公开值 x 与公开参数 s（§4.1 语句级豁免语义）。
inline std::uint64_t arith_shift_public(std::uint64_t x, unsigned s) noexcept {
  if (s == 0) {
    return x;
  }
  // 补码算术右移的无 UB 实现：负数（MSB=1）时符号扩展高 s 位。
  // 分支于 x 的 MSB——x 为公开值（见上契约），非秘密相关分支。
  const std::uint64_t kSignBit = std::uint64_t(1) << 63;
  const std::uint64_t shifted = x >> s;  // 逻辑右移（无符号，无 UB）
  if ((x & kSignBit) != 0) {
    const std::uint64_t kOnes = ~std::uint64_t(0);
    return shifted | (kOnes << (64 - s));  // 高 s 位补 1（符号扩展）
  }
  return shifted;
}

// 截断协议（在线 1 轮，development-plan.md §6.1-5）。
//
// 输入：本方份额 in；截断量 s（公开；定点 s=14 语义下层间重缩放）；
// party（本方角色/通道/party_id——party_id 0 为 P0 分支）；pool（物料池）。
// 物料：pool 中 (trunc_material_type(s), shape=(n)) 的库存（上层 offline
// 阶段 put 或经 LocalMaterialSource generator 补给）。
// 输出：Result<AdditiveShare<Z64, Plain>>——headroom 域内精确等于
// 明文算术右移 floor(x_signed / 2^s)（正确性注记见上）。
// 通信：每元素 1 环元素（c_i 互发，8n 字节 × 双向）。
[[nodiscard]] Result<AdditiveShare<Z64, Plain>> trunc_share(
    const AdditiveShare<Z64, Plain>& in, unsigned s, Party& party, MaterialPool& pool);

}  // namespace sharea::share

#endif  // SHAREA_SHARE_TRUNCATION_H_
