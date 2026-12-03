// ops/backends/ot/triple_ot_silent.h —— 债务 C 任务 1：Silent OT（LS-IKNP）
// raw correlate + 发送端去随机化直构 Beaver triple
// （silent_ot.h 的 LS-IKNP 基础设施 + Gilboa 环加代数的 silent 化）
//
// ============ 方案评估结论（任务书方案 a/b/c） ============
// - 方案 a（Gilboa 位块化/每 OT 承载多位）：不可行——OT 是 1-of-2 选择，
//   payload 打包不改变选择次数（任务书已预判，确认放弃）。
// - 方案 b（IKNP 批量复用）：检查确认现有 triple_ot.cpp 已是单 phase 一次
//   IKNP 全批量（κ=128 Base OT 摊薄到 64n OT）——剩余成本是 KOS 行 + e 帧
//   IO（O(κ·m'/8)），即方案 c 的优化对象（已如此，无独立工作量）。
// - 方案 c（Silent OT 替换 IKNP 扩展层）：**本实现**——但**不走任务书
//   原设的 chosen 模式**，理由见下"chosen 模式否定推导"。
//
// ============ chosen 模式否定推导（诚实降级声明） ============
// 任务书原推："d 帧公开后 choice=c⊕d 与 c 统计独立 ✓ 安全可用"。该论断
// 仅在**逐坐标**意义成立；**联合分布不安全**（silent_ot.h 局限第 1 条的
// 直接后果）：d = c ⊕ r，r ∈ image(A)（κ=128 维公开子空间）⟹ 公开 d 后
// choice 向量被约束在公开陪集 d ⊕ image(A)——当 m > κ（本协议 m=64n，
// n≥3 即触发）时 sender 掌握 m−κ 个 GF(2) 线性约束（子空间成员测试可
// 精确恢复 Gilboa choice 的 m−κ 个线性比特）。Gilboa 的 choice = 本方
// 份额的位分解 ⟹ 这是**确定性的份额线性泄漏**，不可交付。逐 OT 语义
// 安全（d_i 与 c_i 独立）≠ choice 向量联合安全——本条为 chosen 模式
// 不适用 Gilboa 秘密 choice 的完整论证。
//
// ============ 采用路线：raw correlate + 发送端去随机化（cOT 式） ============
// 核心观察：Gilboa 协议**不要求 choice 是预选值**——receiver 侧的 choice
// 等价物（交叉项的被乘 a）本就是随机份额。于是把 receiver 的 a 份额
// **定义为** 64 个 raw OT 随机关联位（SPDZ 式"随机 a 从关联取"）：
//
// 每 phase（X = x·A，x = 对端 b 份额，A = 本方待定 a 份额）：
//   - Silent 离线（帧序同 silent_ot_joint_correlate）：receiver 得
//     (r_j, pads_j)（r_j = 第 j OT 的随机关联位，pads_j = x_frame 的
//     r_j 槽 = H(j, t_j)）；sender 得 x_frame[j] = (x0_j, x1_j) 全对。
//   - **A 的定义**：A_i := Σ_j r_{i·64+j} << j（receiver 本地，随机均匀）。
//   - **去随机化 ρ 帧**（sender → receiver，m×8B——本协议唯一在线帧）：
//     ρ_j := u64(x0_j) − u64(x1_j) + (x_i << j)（u64 = 16B pad 低 8 字节）。
//     掩蔽性：x0−x1 为 AES-PRF 输出（计算性均匀，与 IKNP y 帧掩码同
//     假设族）⟹ ρ 不泄漏 x。
//   - receiver 本地：mval_j = u64(pads_j) + r_j·ρ_j
//       = u64(x0_j) + r_j·(u64(x1_j)−u64(x0_j)) + r_j·(u64(x0_j)−u64(x1_j))
//                                              + r_j·(x_i << j)
//       = u64(x0_j) + r_j·(x_i << j)        ←（x1−x0 项精确对消）
//     v_r[i] := Σ_j mval_j；sender 侧 v_s[i] := −Σ_j u64(x0_j)。
//   - 份额对闭合：v_r + v_s = Σ_j r_j·(x_i<<j) = x_i·A_i ✓（全环加，
//     无异或——与 triple_ot.cpp 环加版 Gilboa 同记号）。
//   - r 全程不出 receiver 本地（无 d 帧）——chosen 模式的陪集泄漏面
//     **彻底消失**（sender 视图 = C/PK/e/χ/check/ρ 帧，均与 r 统计/
//     计算独立——KOS check 帧仅含 t_sum 16B + r_sum 1 bit，IKNP 同型）。
//
// triple 组装（与 make_triple_pair_iknp 完全同构）：
//   Phase1（X1 = a0·b1）：P1 silent sender（x=b1）、P0 silent receiver
//     （a0 := 从 r 派生）；Phase2（X2 = a1·b0）：对称。
//   P0: c0 = a0·b0 + v1r + v2s；P1: c1 = a1·b1 + v1s + v2r ✓。
//
// ============ a 份额熵的诚实声明（LS-IKNP 已知信息论下界） ============
// r = A·r_base（r_base ∈ {0,1}^κ）⟹ a 份额向量联合熵 ≤ κ−1 = 127 bit
// （子空间结构；κ 维 base 熵是 silent OT 的信息论下界，silent_ot.h 局限
// 第 1 条的信息论注记）。**逐元素/成对均匀成立**（a0[i] 是 r_base 的
// 64 个线性独立泛函 ⟹ 给定 sender 视图（仅含 r_sum 1 bit）条件分布仍
// 均匀）：Beaver 在线消费按元素独立（open e=x−a 的掩蔽只需单元素
// 隐藏强度）⟹ 逐元素 64-bit 隐藏达标；联合熵受限如实登记，生产对
// 份额向量联合熵敏感的场景用 make_triple_pair_iknp（r 全熵）。
//
// ============ 通信量对比（n 元素，实测口径见 triple_ot_test 组 4） ============
// 每相位：Base OT DH 帧（C+PK = κ×256B×2）两协议相同；e 帧：IKNP
// κ×2×ceil(m'/8)（线性于 m=64n）vs Silent 恒 4KB；在线：IKNP y 帧
// m×2×16B vs 本协议 ρ 帧 m×8B（2×降）；raw 关联派生零通信。
// n=4：IKNP 核（e+y）28,672+16,384 = 45,056B vs Silent 8,192+4,096 =
// 12,288B（3.7×）；DH 帧两协议同占大头——全量比如实打印（测试组 4）。
//
// ============ 帧序（每相位；与 silent_ot_joint_correlate 一致 + ρ 帧） ============
//   r.send(C)    s.recv(C)     （κ×256B）
//   s.send(PK)   r.recv(PK)    （κ×256B）
//   r.send(e)    s.recv(e)     （恒 4KB）
//   s.send(χ)    r.recv(χ)     （m' 字节）
//   r.send(chk)  s.recv(chk)   （17B）
//   [本地] s: correlation_pads；r: correlation_out（零通信）
//   s.send(ρ)    r.recv(ρ)     （m×8B——去随机化唯一在线帧）
//
// CT 标注（§4.1）：receiver 侧 mval 构造（r 秘密——r·ρ 乘法无分支）与
// sender 侧 ρ/v_s 构造为掩码路径注记；silent_ot 内部路径已由该模块标注。
// 环加/环取负处 SCL_WRAPAROUND 注记（有意环绕）。
#ifndef SHAREA_OPS_BACKENDS_OT_TRIPLE_OT_SILENT_H_
#define SHAREA_OPS_BACKENDS_OT_TRIPLE_OT_SILENT_H_

#include <cstddef>
#include <cstdint>

#include "crypto/prg/prg.h"
#include "registry/material.h"
#include "runtime/party_ctx.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// Silent OT（LS-IKNP raw correlate + 去随机化）交互式 triple 生成
// （元素级；两方各调一次、经 PartyCtx 通道交互）。
// 输出/语义与 make_triple_pair_iknp 完全一致（3 段 [a,b,c]、池化键同
// triple_material_type、c0+c1 ≡ (a0+a1)(b0+b1) mod 2^64）。
// 差异仅在份额分布（a 份额联合熵 κ−1，见头注"熵声明"）与通信量（头注
// 对比表）。n 上界 = kSilentMaxOt/64（资源护栏）。
[[nodiscard]] Result<MaterialHandle> make_triple_pair_silent(
    std::size_t n, sharea::crypto::prg::Prg& prg, PartyCtx& ctx);

// ============ 矩阵级推广（make_triple_matmul_silent；批次 1 债务） ============
// 元素级 raw correlate 直构的矩阵积推广：C = A·B 的交叉项 X1 = a0·b1、
// X2 = a1·b0 是矩阵积（A 份额 M×K、B 份额 K×N）。**选型分析（如实）**：
// - Gilboa 全外积直构：A 的位分解 × B 全部 KN 值 = 64·K²·MN OT——外积含
//   C 元素之外的 K−1 倍冗余积项，K 倍劣，弃；
// - 逐 (i,j) 输出元素循环（每元素独立 phase）：OT 数同 64·K·MN，但 DH 帧
//   （C+PK 2×32KB）/e 帧/KOS 每相位固定开销 ×MN 次——劣一个量级以上，弃；
// - **本实现（单 phase 批量矩阵直构）**：X1[i][j] = Σ_k a0[i][k]·b1[k][j]
//   按 (i,k,l)（l = a0 元素位）展开——choice = a0 的 64 位分解（64·MK OT，
//   **与 N 无关**）；sender 的 KN 个 B 列值经 ρ 帧多值承载：同一 OT 关联
//   (pad, r) 对 N 个输出列复用——恒等式 pad + r·(x0−x1+v) = x0 + r·v 对
//   任意 sender 值 v 逐值成立（(x1−x0) 项逐值对消），多值 ρ 不扩大泄漏面
//   （ρ^{(j)} 间共享的 x0−x1 是 PRF 输出差，与单值版同掩蔽假设族）。
// 成本量级（两相位合计，实测口径见 triple_ot_test 组 5）：
//   OT 数 = 128·M·K（与 N 无关——B 的 KN 值不占 OT）；
//   ρ 帧（唯一在线帧）= 2×64·M·K·N·8B = 1024·MKN B（比元素级宽 N 倍——
//   多值承载的代价）；DH 帧 4×32KB、e 帧 2×4KB（silent 家族恒定项）。
// 帧序与元素级 run_silent_phase 逐帧一致（仅 ρ 帧加宽 N 倍）。
//
// 熵声明（矩阵级更强约束，如实登记）：A 份额**整矩阵**联合熵 ≤ κ−1 =
// 127 bit（同一 r_base 派生——元素级是每组 n 元素 ≤127bit，矩阵级是全
// MK 元素联合受限）；逐元素/成对均匀仍成立（每元素是 r_base 的 64 个
// 线性独立泛函，Beaver 在线消费按元素独立）。联合熵敏感场景用 dealer 版
// make_triple_matmul（全熵）。
//
// 输出布局与 dealer 版 make_triple_matmul 完全一致（[A(MK); B(KN); C(MN)]
// 行主序、池化键同 triple_material_type + triple_matmul_shape）——
// matmul-ot kernel acquire/online 全路径无感替换（测试：triple_ot_test
// 组 5 布局一致性 + ops_test silent-triple matmul 组端到端对拍）。
// MK 上界 = kSilentMaxOt/64（资源护栏，超出返回 kInvalidArgument）。
[[nodiscard]] Result<MaterialHandle> make_triple_matmul_silent(
    std::uint32_t m, std::uint32_t k, std::uint32_t n,
    sharea::crypto::prg::Prg& prg, PartyCtx& ctx);

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_TRIPLE_OT_SILENT_H_
