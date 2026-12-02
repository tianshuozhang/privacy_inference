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

// ---- RSS Beaver 三方乘（在线 1 轮；三方互发 e_i → e 公开）----
// 输入：本方 ([x]_i, [y]_i)、本方 triple 段（a_i,b_i,c_i——从物料解出）、
// 本方 party_id（0/1/2）；输出 [z]_i。
// **三方通道**：PartyCtx 的 IChannel 只连一个对端（2PC 假设）——3PC 需要
// 两两三条通道。契约：本函数经 ctx 的通道收发**约定为"向右环"**
//（P_i 发 P_{i+1 mod 3}）+ 从左收（P_{i-1 mod 3}）——即每方 send 一帧
// e_i 给右邻、recv 左邻帧；e 公开 = 三方和——两帧（右发+右收经另一条）。
// 调用方（sim 三方编排）保证环形拓扑（ch01/ch12/ch20 三条，各方
// "右发左收"用同一通道索引——运行时 3PC 通道约定见 sim 侧注释）。
Status rss_beaver_mul(const std::uint64_t* x_i, const std::uint64_t* y_i,
                      const std::uint64_t* a_i, const std::uint64_t* b_i,
                      const std::uint64_t* c_i, bool is_p0,
                      std::uint64_t* z_i, std::size_t n, PartyCtx& ctx);

}  // namespace sharea::share

#endif  // SHAREA_SHARE_RSS_H_
