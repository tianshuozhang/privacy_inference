// ops/backends/ot/triple_ot.h —— M4+ 债务接线：IKNP 交互式 Beaver triple
// 生成（替换 dealer 版 make_triple_pair；development-plan.md §2.2 线性层
// ot 行"预处理 OT"+债务台账"matmul dealer 版换 IKNP 交互式生成"）
//
// ============ 协议（OT-based Beaver triple，IKNP raw correlate 路线） ============
// 双方交互生成 (a, b, c=ab) 的加法份额——无 dealer：
// **每元素一次 128-bit OT**（IKNP 扩展批量；16B payload = 2×64bit 打包）：
//   - P0 选随机 <a>_0；P1 选随机 <b>_1；
//   - OT 方向：P1 为 receiver（choice = b 的某个随机位拆分……）——
//     **最小正确路线（本实现）**：经典 Gilboa-Nofar 式逐位 OT 太重；
//     采用 **随机 OT correlate 直构**：P0/P1 经 IKNP 各得随机相关对
//     (r0^i, r1^i)（sender 知两值，receiver 知其一）——
//   **简化协议（Yao 式 2-of-3 本地自由乘）不可行**；本实现用**两轮
//   OT 交换直构 triple**（semi-honest 标准"OT extension triple"最朴素版）：
//     1) P0 用 PRG 选 a 份额 <a>_0；P1 选 <b>_1；（a, b 明文不存在）
//     2) 经 1-out-of-2 OT（P1 sender, P0 receiver, choice=c_i）交换
//        <b>_0 与 c 的份额关联对——具体见 triple_ot.cpp 推导（数值对拍
//        兜底：tests/ops_test 回归 + 本文件配套 triple_ot_test）。
// **本 M4+ 版范围**：元素级 triple（n 元素）——矩阵 triple = 元素级
// 推广（make_triple_matmul 同模式扩展，矩阵版接线后续项）。
//
// ============ 与 dealer 版的关系 ============
// dealer 版保留（SimPair 便捷 API/测试编排用）；**新 IMaterialSource 档
// （OtsMaterialSource——两方交互式入池）供生产部署**：在线阶段 kernel
// 代码完全不变（§5.3 机制三——物料的来源可替换是当初设计的落点）。
#ifndef SHAREA_OPS_BACKENDS_OT_TRIPLE_OT_H_
#define SHAREA_OPS_BACKENDS_OT_TRIPLE_OT_H_

#include <cstdint>

#include "crypto/prg/prg.h"
#include "registry/material.h"
#include "runtime/party_ctx.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// IKNP 交互式 triple 生成（元素级；两方各调一次、经 PartyCtx 通道交互）。
// 输出：本方 triple 物料份额 handle（3 段 [a,b,c]——与 dealer 版同布局，
// 池化键同 triple_material_type）。
// 双方约定语义：P0 持 (a0, b0, c0)、P1 持 (a1, b1, c1)，满足
// (c0+c1) ≡ (a0+a1)·(b0+b1)（mod 2^64）——数值对拍在 tests 兜底。
[[nodiscard]] Result<MaterialHandle> make_triple_pair_iknp(
    std::size_t n, sharea::crypto::prg::Prg& prg, PartyCtx& ctx);

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_TRIPLE_OT_H_
