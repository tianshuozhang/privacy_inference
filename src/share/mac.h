// share/mac.h —— SPDZ 式 global MAC 认证层（M4-6.5-1，AuthLevel=Mac 特化）
// （development-plan.md §7.2/§7.3、§6.5-1；coding-standard.md §4.2/§4.4/§4.8）
//
// ============ 协议依据（SPDZ/MASCOT 一系，只学思想纯自实现） ============
// **全局 MAC key** α：dealer 生成后**份额化**分持两方（<α>_0 + <α>_1 = α，
// α 从不重构——任何一方单独不知 α）。
// **认证份额**：对秘密 x（加法份额 <x>_i），附 MAC 值 m = α·x 的加法份额
// <m>_i。两方份额联合满足：
//   <m>_0 + <m>_1 = α·(<x>_0 + <x>_1)（mod 2^64）
// **在线校验（MAC 开口）**：挑战方（client）选公开随机 r，双方交换
//   c_i = r·<x>_i、g_i = r·<m>_i（即以公开线性系数 r 作用份额与 MAC 份额）；
//   重构公开 c = c_0+c_1、g = g_0+g_1；再交换 <α>_i·c——校验
//   g ≡ (<α>_0·c + <α>_1·c)（即 g = α·c = α·r·x = r·m ✓）。
//   恶意方伪造 x' ≠ x 且配套 m' 不满足关系时，以 1/2^64 概率通过（r 未知）。
// **语义档（§7.4）**：本层达到 abort-with-detection（检出即中止），
// 概率语义 1−2^-64（r 为 64-bit 挑战）。
//
// ============ 与 AdditiveShare 的组合 ============
// AuthLevel=MacTag 的 AdditiveShare<R, MacTag>：底层 SecretVec 双倍长——
// 前半为 <x> 份额、后半为 <m>=<α·x> MAC 份额（布局契约见 MacShare 便捷
// 别名）；加法/数乘在两段上同式进行（线性操作保持 MAC 关系）；reveal 后
// 校验（check_mac）经 IChannel 一轮开口。
//
// 物料：MAC bootstrap（α 份额对 + 首批认证份额拆分）经 MaterialPool，
// type = mac_material_type()（键含用途）；dealer 生成侧在测试/物源注入。
// SCL_WRAPAROUND：全部环运算有意环绕（§4.4 标注口径）。
//
// 安全注记（§4.8）：MAC 校验失败消息不含任何差值/份额内容
// （"verification failed (party, round)" 口径）。
#ifndef SHAREA_SHARE_MAC_H_
#define SHAREA_SHARE_MAC_H_

#include <cstdint>
#include <vector>

#include "registry/material.h"
#include "runtime/party.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/auth.h"
#include "utils/result.h"

namespace sharea::share {

// ---- MAC 物料类型（"ops.share.mac.bootstrap"：α 份额对 + 认证拆分段）----
inline constexpr const char* kMacMaterialName = "ops.share.mac.bootstrap";
MaterialTypeId mac_material_type();

// MacShare 布局：SecretVec 长度 2n——[0,n) 数据份额、[n,2n) MAC 份额。
using MacShare = AdditiveShare<Z64, MacTag>;

// ---- 认证拆分（dealer/测试注入；份额化 x 与 m=α·x）----
// 输入：秘密 x[n]、全局 α（dealer 持有明文——**α 只存在于 dealer 侧**）。
// 输出两方各 (data_share, mac_share)：数据 mask 任取 d_i，
//   <x>_i = x_i + d_i 模式（P0: x+mask, P1: −mask）；
//   MAC 值 m_i = α·x_i；MAC 份额同模式拆分（m_0 + m_1 = m）。
// mask 经调用方传入（share 层不做随机性生成，§5.1-4 同口径）。
std::pair<MacShare, MacShare> split_secret_mac(
    const std::uint64_t* x, const std::uint64_t* alpha,
    const std::uint64_t* data_mask, const std::uint64_t* mac_mask,
    std::size_t n);

// ---- 认证份额线性代数（两段同式；线性保持 MAC 关系）----
// y = x + y（数据段+MAC 段分别环加）。
MacShare mac_add(const MacShare& a, const MacShare& b);
// y = c·x（c 公开常数——**单方承担**（is_p0 乘全量 c 加进份额，P1 零；
// 与 6 处历史 bug 同型的防御口径：份额加公开常数贡献只一方承担）。
// 注意 c·<x>_i 份额直乘即可（乘公开常数双方同乘保持份额和）；MAC 段同乘。
MacShare mac_scale_public(const MacShare& a, std::uint64_t c, bool is_p0);

// ---- MAC 开口校验（在线 1 轮，abort-with-detection 1−2^-64）----
// 输入：本方 (data,mac) 份额对（MacShare 或分离段）；公开挑战 r。
// 协议：双方交换 r·<x>_i 与 r·<m>_i → 公开 c,g；再交换 <α>_i·c；
//   校验 g == (<α>_0+<α>_1)·c。α 份额经 alpha_share 参数传入（本方 <α>_i）。
// 失败：kVerificationFailed（消息不含差值——§4.8）。
// 返回：ok / err（含 PartyCtx 通道错误透传）。
Status check_mac(const std::uint64_t* x_share, const std::uint64_t* mac_share,
                 const std::uint64_t* alpha_share, std::uint64_t r,
                 std::size_t n, PartyCtx& ctx);

// ---- MAC bootstrap（dealer 侧辅助：生成 α 与份额对）----
// α 与数据/ MAC mask 全经调用方 Prg/dealer 流（测试固定种子可复现）。
// 输出：alpha_share 两方（<α>_0, <α>_1——dealer 明文 α 不出）。
// 布局：MaterialHandle data = [x0, m0, x1, m1, alpha0, alpha1]？——
// 简化契约：直接返回份额结构体（不走 MaterialPool——bootstrap 是一次性
// 系统参数，非池化物料；池化物料用于 Beaver triple 认证等 per-kernel 消耗）。
struct MacBootstrap {
  std::uint64_t alpha[2];  // <α>_0, <α>_1（两方各持一份；明文 α 不保存）
};
MacBootstrap make_mac_bootstrap(std::uint64_t seed_lo, std::uint64_t seed_hi);

}  // namespace sharea::share

#endif  // SHAREA_SHARE_MAC_H_
