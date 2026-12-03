// share/rss.h —— 3PC 复制秘密分享（RSS）份额层（M4-6.5-2）
// （development-plan.md §2.2 线性层 ss3pc 后端 / §6.5-2；ABY3/Falcon 路线，
// 只学思想纯自实现）
//
// ============ 协议依据 ============
// **3PC 加法份额**：x = [x]_0 + [x]_1 + [x]_2（mod 2^64）——三方各持一份。
// 线性运算（加/数乘/矩阵乘的线性部分）本地零通信；乘法经 RSS triple：
//   dealer 生成 a,b,c=ab 的三方份额（和式 = 明文关系）；
//   在线：e_i = [x]_i − [a]_i 三方互发 → e 公开（三方和）；
//         [z]_i = [c]_i + e·[y]_i + f·[x]_i − [P0]·e·f
//   （与 2PC Beaver 同式，三方和 = x·y ✓——线性层在线 1 轮）
// **replication（ABY3 完整版）**为 (i, i+1) 复制对——本层先做**和式加法
// 3PC 份额**（最小可用，三方互发 e_i 三方均可重构 e；Falcon 通信更优的
// P0↔P1 复制重构留 M4 后续优化——头注如实声明降级口径）。
// **安全**：三方至多一方恶意（dishonest-minority 不合谋假设——§2.1
// 3PC 档定位）；恶意方单独伪造 e' 会被另两方重构的 e 投票检出
// （2-of-3 一致性——校验在 malicious 档 ss3pc 后端，semi-honest 档直过）。
//
// 布局：RssShare = SecretVec（单段三方份额之一）；triple 物料三方各持
// (a,b,c) 份额段（3 段 3n words——MaterialHandle 3 方独立入池）。
// SCL_WRAPAROUND：环运算有意环绕（§4.4 口径）。
#ifndef SHAREA_SHARE_RSS_H_
#define SHAREA_SHARE_RSS_H_

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "registry/material.h"
#include "runtime/party.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "utils/result.h"

namespace sharea::share {

// ---- RSS triple 物料类型（"ops.share.rss.triple"：三方各 3 段 3n）----
inline constexpr const char* kRssTripleMaterialName = "ops.share.rss.triple";
MaterialTypeId rss_triple_material_type();

// RssShare：三方加法份额之一（复用 SecretVec 载体；类型别名语义锚）。
using RssShare = SecretVec;

// ---- 三方 dealer triple 生成（dealer 明文 a,b,c=ab；三方份额拆分）----
// 输出三方各 (a,b,c) 份额段——MaterialHandle ×3（调用方入各方池）。
// 掩码经调用方 mask 流（3 组 3n words）。
std::array<MaterialHandle, 3> make_rss_triple_material(
    const std::uint64_t* a, const std::uint64_t* b, const std::uint64_t* mask,
    std::size_t n);

// ---- RSS Beaver 三方乘（在线 1 轮广播；三方互发 e_i → e 公开）----
// 输入：本方 ([x]_i, [y]_i)、本方 triple 段（a_i,b_i,c_i——从物料解出）、
// 本方 party_id（0/1/2）；输出 [z]_i。
//
// **三方通道契约（真三方拓扑，债务 B 任务 1 重写）**：
// PartyCtx 必须挂双通道（party_ctx.h 双通道扩展）——
//   ctx.channel()  = P_i → P_{i+1 mod 3}（"右"邻，ch_right）；
//   ctx.channel2() = P_i → P_{i+2 mod 3}（"左"邻，ch_left）。
// 三条 pair 通道成环：ch01/ch12/ch20（P_i 的两端分别在 (i,i+1) 与 (i,i+2) 对）。
//
// **三方帧序表（e/f 广播轮 + 校验回发轮——deadlock-free 对称证明）**：
// 本协议在线只有一轮广播 + 一轮校验回发，每方帧序完全对称（三方同序）：
//   P_i:  ① send ef_i → ch_right（发右邻 P_{i+1}）
//         ② send ef_i → ch_left （发左邻 P_{i+2}——广播第二副本）
//         ③ recv ← ch_right     （收 P_{i+1} 的广播 ef_{i+1}）
//         ④ recv ← ch_left      （收 P_{i+2} 的广播 ef_{i+2}）
//         ⑤ send ef_{i+1} → ch_right、send ef_{i+2} → ch_left
//            ——校验回发：把 ③④ 收到的两帧**原路回发**（同一通道对回给
//              发送方——发送方比对回发帧与其原始广播的一致性）
//         ⑥ recv ← ch_right、recv ← ch_left（收 ⑤ 的两帧回发）
//
// **⑥ 的校验锚（回发语义推导）**：pair(i, i+1) 上 P_i 的 ⑤ 回发帧
// = ef_{i+1}（P_i 从 P_{i+1} 收到的）→ P_{i+1} 在 ⑥ 从其左通道收到的
// = 自己广播的回发副本；同理 ⑥ 在两个通道上收到的两帧都应等于
// **本方自己的原始广播 ef_i**——校验式：echo_right == ef_i 且
// echo_left == ef_i（不等 → kVerificationFailed）。
// 检出面（双向全覆盖）：
//   a) 本方广播在任一通道方向被篡改 → 本方 echo 不等 ef（自己检出）；
//   b) 本方收到的帧被篡改 → 本方 ⑤ 回发的是被篡改帧 → 发送方 echo 不等
//      其原始广播（发送方检出）。
// 任一通道帧被篡改必被至少一方检出（tests/adversary TamperChannel 用例）。
//
// **deadlock-free 证明（对称帧序）**：三方执行完全相同的帧序 ①~⑥。
// 同步点分析（SimChannel send 不阻塞、recv 阻塞等帧）：
//   - 阻塞点只有 ③④ 的 recv：③ 需要 P_{i+1} 已执行 ②（把 ef_{i+1} 发到
//     它的左通道 = 本方的右通道）——而 ①② 都是 send（非阻塞）且在 recv 前，
//     故任何一方的 ③ 必然最终满足（最坏等待其余两方完成各自 ②——无环等待）；
//   - ⑤ 的 send 非阻塞；⑥ 的 recv 需要 P_{i+1} 的 ⑤（发往本方）——同理
//     ⑤ 在各自 ④ 之后、无阻塞依赖，最终满足。
//   - 等待图无环：帧序全局偏序 ①② < ③④ < ⑤ < ⑥，三方同偏序——
//     不存在 A 等 B 且 B 等 A 的循环（对比：非对称帧序"一方先 recv 后 send
//     另一方先 send 后 recv"的单线程顺序调用是经典死锁——交互协议多线程
//     编排铁律的来源；本协议因三方对称 + send 先行无此风险）。
Status rss_beaver_mul(const std::uint64_t* x_i, const std::uint64_t* y_i,
                      const std::uint64_t* a_i, const std::uint64_t* b_i,
                      const std::uint64_t* c_i, bool is_p0,
                      std::uint64_t* z_i, std::size_t n, PartyCtx& ctx);

}  // namespace sharea::share

#endif  // SHAREA_SHARE_RSS_H_
