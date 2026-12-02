// crypto/ot/iknp.h —— IKNP OT 扩展 + KOS 一致性校验（development-plan.md §2.3、
// §6.1-6；coding-standard.md §4.1 掩码路径 CT、§4.2/§4.3）
//
// 职责宪章（§5.2）：crypto/ot 的批量 OT 与 raw correlate 接口——不知道 MatMul。
//
// ============ 协议（IKNP03 + KOS15 一致性校验；安全等级 SemiHonest+校验） ============
// 记号：κ = 128（Base OT 对数 = 矩阵列宽）；m = 扩展 OT 对数；
// m' = m + κ + 64 = m + 192（扩展行 + KOS 校验行）。
// 矩阵 T ∈ {0,1}^{m'×κ}（receiver 持有；行 t_i ∈ {0,1}^κ）。
//
// **Base OT 方向反转**（IKNP 核心）：
//   - 扩展 receiver（choice 方，持 r ∈ {0,1}^{m'}）= Base OT 的 **payload 方**
//     （NpSender）：第 j 对 payload = (T_{*,j}, T_{*,j} ⊕ r)（m'-bit 列，
//     LSB-first 打包为 col_len = ceil(m'/8) 字节）；
//   - 扩展 sender（消息方）= Base OT 的 **choice 方**（NpReceiver(s_j)），
//     持随机 s ∈ {0,1}^κ（秘密）。
//   Base OT 后：sender 持 Q（按列收，按行用）：Q_{i,j} = T_{i,j} ⊕ (s_j·r_i)，
//   即行形式 q_i = t_i ⊕ (r_i · s)。
//
// **扩展（sender→receiver 单轮消息）**：
//   y_b^i = m_b^i ⊕ H(i, q_i ⊕ b·s)，i ∈ [m]，b ∈ {0,1}；
//   一致性：q_i ⊕ b·s = t_i ⊕ (r_i⊕b)·s；b = r_i 时 = t_i（receiver 可解）；
//   b ≠ r_i 时 = t_i ⊕ s（s 秘密 → m_{1-r_i} 隐藏）。
//   receiver：m_{r_i} = y_{r_i}^i ⊕ H(i, t_i)。
//
// **KOS 一致性校验**（Keller-Orsini-Scholl'15，防 receiver 跨列用不一致 r 的
// 经典攻击；检出概率 ≥ 1 - 2^{-64}）：
//   1. receiver 生成公开随机 χ ∈ {0,1}^{m'}（Prg；χ 帧发给 sender——**χ 由
//      receiver 生成**：r 经 Base OT 传递之前 χ 即可确定（χ 与 r 独立，
//      receiver 无自适应窗口；次序安全性等价，实现选 receiver 生成）；
//   2. receiver 发 check_frame = (t_sum = ⊕_{i:χ_i=1} t_i（κ-bit），
//      r_sum = ⊕_{i:χ_i=1} r_i（1 bit）)；
//   3. sender 校验：t_sum ⊕ (r_sum · s) ==? ⊕_{i:χ_i=1} q_i。
//      推导（诚实时）：⊕χ_i q_i = ⊕χ_i (t_i ⊕ r_i·s) = t_sum ⊕ r_sum·s ✓；
//      不一致列攻击者（列 j 用 r^{(j)} ≠ r）：通过 ⟺ ⊕χ_i r^{(j)}_i == r_sum
//      对全部 s_j=1 的 j——χ 均匀下概率 ≤ 2^{-64}。
//
// **安全等级声明**：IKNP(semi-honest) + KOS 校验（检出恶意 receiver 行不一致）
// ≠ 完整 malicious（恶意 sender 未防——M4 §7 按后端分档处理）。
//
// ============ H（IKNP 掩码哈希，AES-PRF 形式） ============
// H(i, v16) = AES_{v16}(blk(i))：以 128-bit 行 v 为密钥、索引块 blk(i) 为明文
// （blk(i) = 0x49 || LE64(i) || 0x00×7——域分离 + 索引绑定，抗跨行掩码重用）。
//
// ============ 接口模式（依赖方向，任务书 + check-deps 规则 1） ============
// crypto/ot 不 include runtime/channel。**纯缓冲区 API**（与 share/truncation
// 的"协议函数收 Party&"模式不同——那是 share 层（允许依赖 runtime）；crypto
// 层必须零上层依赖，调用方（ops/backends、sim 层）经 IChannel 交换下列帧）：
//   帧 1（recv→send）：C frame（κ×256B，Base OT 第 1 步：receiver 侧产 C）；
//   帧 2（send→recv）：PK frame（κ×256B：sender 侧 choice s 下产 PK）；
//   帧 3（recv→send）：e frame（κ×2×col_len：receiver 侧加密列对）；
//   帧 4（recv→send）：χ frame（m' 字节，每字节 0/1）；
//   帧 5（recv→send）：check frame（17B：t_sum 16B + r_sum 1B）；
//   帧 6（send→recv）：y frame（m×2×16B）。
// 单进程联合入口 iknp_joint_ot（sim/测试直接调；内部同帧交换，无网络）。
//
// 秘密存储（§4.2）：T/r/s/Q 一律 SecretVec；随机性（§4.3）：Prg。
//
// CT 标注（§4.1：OT 扩展掩码路径）：receiver 侧列掩码构造（T_{*,j} ⊕ r——r
// 秘密，掩码路径）与 sender 侧 y 掩码（q_i ⊕ b·s——s 秘密）为 SCL_CT 函数
// （ct-inventory 登记）。接收侧 y_{r_i} 选择用掩码算术（无 if(r_i)）。
#ifndef SHAREA_CRYPTO_OT_IKNP_H_
#define SHAREA_CRYPTO_OT_IKNP_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "crypto/ot/base_ot.h"
#include "crypto/prg/prg.h"  // SCL_CT_ANNOTATE 宏
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::ot {

// 安全参数（Base OT 对数 = 矩阵列宽）。
inline constexpr std::size_t kIknpKappa = 128;
// KOS 校验行数（κ+64：校验强度 ≥ 64 bit）。
inline constexpr std::size_t kKosCheckRows = kIknpKappa + 64;
// 扩展 OT payload 宽度（16 字节，掩码 = 单 AES 块）。
inline constexpr std::size_t kIknpMsgBytes = 16;
// KOS check frame 长度（t_sum 16 + r_sum 1）。
inline constexpr std::size_t kKosCheckFrameBytes = kIknpMsgBytes + 1;

// 位工具（LSB-first 打包：字节 v[i>>3] 的 bit (i&7)）。
namespace iknp_detail {
inline std::uint8_t get_bit(const std::uint8_t* v, std::size_t i) noexcept {
  return static_cast<std::uint8_t>((v[i >> 3] >> (i & 7)) & 1u);
}
inline void set_bit(std::uint8_t* v, std::size_t i, std::uint8_t b) noexcept {
  const std::uint8_t mask = static_cast<std::uint8_t>(1u << (i & 7));
  v[i >> 3] = static_cast<std::uint8_t>((v[i >> 3] & static_cast<std::uint8_t>(~mask)) |
                                       (mask & static_cast<std::uint8_t>(-(b & 1u))));
}
}  // namespace iknp_detail

// ---- 扩展 sender（消息方；秘密：s；Base OT 后持 Q 行）----
class IknpSender {
public:
  IknpSender() noexcept;
  ~IknpSender() = default;
  IknpSender(const IknpSender&) = delete;
  IknpSender& operator=(const IknpSender&) = delete;
  IknpSender(IknpSender&&) noexcept = default;
  IknpSender& operator=(IknpSender&&) noexcept = default;

  // Base OT 帧 2（本方 choice 方：生成 s；对每个 C_j 产 PK_j = g^r·C^{s_j}）。
  // 输入：c_frame（κ×kNpDhFieldBytes，对端产）；输出：pk_frame 同宽。
  // num_ot（m）在本调用设定（两方一致契约：与对端 choices 长度一致）。
  [[nodiscard]] Status base_ot_step1(const std::uint8_t* c_frame, std::size_t num_ot,
                                     std::uint8_t* pk_frame);

  // Base OT 帧 3（解 e_frame：第 j 对得 m_{s_j} = T_{*,j} ⊕ (s_j·r) → Q 按行存）。
  [[nodiscard]] Status base_ot_step2(const std::uint8_t* e_frame);

  // KOS 帧 4（本方生成 χ；Prg）。
  [[nodiscard]] Status kos_make_chi(std::uint8_t* chi_frame);

  // KOS 校验（帧 5 输入）：t_sum ⊕ (r_sum·s) ==? ⊕_{i:χ_i=1} q_i。
  // 失败返回 kVerificationFailed（消息不含值差——差值即泄露，§4.8）。
  [[nodiscard]] Status kos_verify(const std::uint8_t* check_frame);

  // 帧 6：y_b^i = m_b^i ⊕ H(i, q_i ⊕ b·s)（掩码路径 SCL_CT）。
  [[nodiscard]] Status transfer(const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                                std::uint8_t* y_frame);

  std::size_t num_ot() const noexcept { return m_num_ot; }
  std::size_t mprime() const noexcept { return m_mprime; }
  std::size_t col_len() const noexcept { return m_col_len; }

private:
  std::size_t m_num_ot = 0;
  std::size_t m_mprime = 0;   // m' = m + kKosCheckRows
  std::size_t m_col_len = 0;  // ceil(m'/8)
  sharea::SecretVec m_s;         // s ∈ {0,1}^κ（LSB-first 打包 16B）
  sharea::SecretVec m_q;         // Q（m' 行 × 16B，行存储）
  sharea::SecretVec m_chi;       // χ（m' 字节 0/1）
  // Base OT choice 方实例（持每对 NP 秘密 r_j；跨 step1→step2 存活）。
  std::vector<NpReceiver> m_np_base;
  bool m_have_q = false;
};

// ---- 扩展 receiver（choice 方；秘密：r、T）----
class IknpReceiver {
public:
  IknpReceiver() noexcept;
  ~IknpReceiver() = default;
  IknpReceiver(const IknpReceiver&) = delete;
  IknpReceiver& operator=(const IknpReceiver&) = delete;
  IknpReceiver(IknpReceiver&&) noexcept = default;
  IknpReceiver& operator=(IknpReceiver&&) noexcept = default;

  // Base OT 帧 1（本方 payload 方：生成 T 与 r；产 κ 个 NpSender 的 C）。
  [[nodiscard]] Status base_ot_step1(const std::uint8_t* choices, std::size_t num_ot,
                                     std::uint8_t* c_frame);

  // Base OT 帧 3（加密 payload 对 (T_{*,j}, T_{*,j} ⊕ r) → e_frame）。
  // 掩码路径 SCL_CT（T 列 ⊕ r——r 秘密；掩码算术无分支）。
  [[nodiscard]] Status base_ot_step2(const std::uint8_t* pk_frame, std::uint8_t* e_frame);

  // KOS 帧 5（输入 χ 帧）：t_sum = ⊕χ_i t_i、r_sum = ⊕χ_i r_i → check_frame。
  [[nodiscard]] Status kos_check(const std::uint8_t* chi_frame, std::uint8_t* check_frame);

  // 帧 6（输入 y 帧）：m_{r_i} = y_{r_i}^i ⊕ H(i, t_i) → out（m×16B）。
  // y_{r_i} 选择：掩码算术（无 if(r_i)，§4.1）。
  [[nodiscard]] Status open(const std::uint8_t* y_frame, std::uint8_t* out);

  std::size_t num_ot() const noexcept { return m_num_ot; }
  std::size_t mprime() const noexcept { return m_mprime; }
  std::size_t col_len() const noexcept { return m_col_len; }

private:
  std::size_t m_num_ot = 0;
  std::size_t m_mprime = 0;
  std::size_t m_col_len = 0;
  sharea::SecretVec m_t;    // T（m' 行 × 16B，行存储）
  sharea::SecretVec m_r;    // r（LSB-first 打包 col_len 字节）
  sharea::SecretVec m_chi;  // χ（m' 字节 0/1；kos_check 生成并公开）
  // Base OT payload 方实例（持每对 NP 秘密 a_j；跨 step1→step2 存活）。
  std::vector<NpSender> m_np_base;
};

// ---- 单进程联合入口（sim/测试；两侧同帧交换，无网络）----
// choices：m 字节（每字节 0/1）；msgs0/msgs1：各 m×16B；out_mb：m×16B。
[[nodiscard]] Status iknp_joint_ot(const std::uint8_t* choices, std::size_t num_ot,
                                   const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                                   std::uint8_t* out_mb);

}  // namespace sharea::crypto::ot

#endif  // SHAREA_CRYPTO_OT_IKNP_H_
