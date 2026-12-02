// crypto/ot/silent_ot.h —— Silent OT（LS-IKNP：Linear-Seeded IKNP，VOS/PCG 路线）
// （development-plan.md §2.3、§6.3-1；coding-standard.md §4.1 掩码路径 CT、
// §4.2/§4.3）
//
// 职责宪章（§5.2）：crypto/ot 的批量 OT 与 raw correlate 接口——不知道 MatMul。
//
// ============ 协议选型（§6.3-1 定稿理由） ============
//
// **LS-IKNP（Linear-Seeded IKNP）**：IKNP 的 T 矩阵与 choice 向量 r 从
// "独立均匀"改为"公开 GF(2) 线性映射 A 作用于 κ 比特种子"（VOS 系
// ——矩阵结构由种子经线性扩张决定而非传输；Boyle et al. 2019 PCG
// 框架的无噪声可实现子路线，与 libOTe SilentOT/soft-spoken 的
// expand 步骤同族——只学思想，纯自实现）。
//
// 对比备选（任务书要求给理由）：
// 1. **PCG-LPN（Boyle noisy 编码）**：安全归约到 LPN 假设 + 噪声参数——
//    NCS 网络封锁无法核对文献参数（噪声率/维度与 correlation-robustness
//    的匹配），参数选错是静默安全损失。**放弃**。
// 2. **Soft-spoken horn / BLR 2023**：分组编码 + LPN 校验，实现复杂度
//    高（P6 正确性优先），且其 silent 性同样依赖 LPN。**放弃**。
// 3. **LS-IKNP（选定）**：无噪声、纯 GF(2) 线性扩张——正确性可归约到
//    已验证的 IKNP 代数（推导见下），安全性不引入新假设（T 仍是全熵
//    种子经 AES-PRF 展开，与 Prg 同假设族）。
//
// ============ 构造（推导链） ============
//
// 记号同 IKNP（κ=128；m = OT 对数；m' = m + 192）。公开矩阵
// A ∈ {0,1}^{m'×κ}（AES-PRF 公开密钥派生，两端独立展开一致；每行
// 非零 w.h.p.——零行概率 2^{-128}，见头注"局限"）。秘密：
// - receiver：σ（T_base 种子）、r_base ∈ {0,1}^κ；
// - sender：s ∈ {0,1}^κ。
//
// T_base ∈ {0,1}^{κ×κ}：行 k = AES_σ(0x53||LE64(k))（receiver 持 σ 展开）。
// T 与 r 定义为 T_base/r_base 的 A-线性像：
//   t_i = ⊕_{k:A_{i,k}=1} t_base_k；r_i = ⊕_{k:A_{i,k}=1} r_base_k。
//
// **Base OT（κ 对，payload 恒 16B）**：第 j 对 payload =
//   (T_base_{*,j}, T_base_{*,j} ⊕ r_base)（列 = κ-bit LSB-first 打包 16B）。
// sender 得 Q_base，行 k：q_base_k = t_base_k ⊕ r_base_k·s
//   ——IKNP 代数在 base 层（m''=κ 行）逐字成立。
//
// **线性扩张（silent 核心——sender 端本地计算，零通信）**：
//   q_i := (A·Q_base)_i = ⊕_{k:A_{i,k}=1} q_base_k
//        = ⊕_{k:A_{i,k}=1} (t_base_k ⊕ r_base_k·s)
//        = t_i ⊕ r_i·s          ← GF(2) 线性分配（标量 r_i·s 对行和分配）
//   ——IKNP 的 q_i = t_i ⊕ r_i·s 恒等式在扩张后**逐行保持**。
//
// **KOS 校验（full 层，χ ∈ {0,1}^{m'}）**：令 w = χᵀ·A ∈ {0,1}^κ
//   （两端从公开 χ、A 独立计算）：
//   t_sum = ⊕_{i:χ_i} t_i = ⊕_{k:w_k} t_base_k；
//   r_sum = ⊕_{i:χ_i} r_i = ⊕_{k:w_k} r_base_k；
//   sender 校验 ⊕_{i:χ_i} q_i = ⊕_{k:w_k} q_base_k ==? t_sum ⊕ r_sum·s
//   （推导同 IKNP KOS；base 层 r_base 跨列不一致检出与 IKNP 同型）。
//
// **两种消费模式**：
// 1. **raw correlate（随机 choice 关联——本协议的主产品，零在线通信）**：
//    sender 本地：x_b^i = H(i, q_i ⊕ b·s)；receiver 本地：x_r^i = H(i, t_i)
//    = x_{r_i}^i（q_i ⊕ r_i·s = t_i）。sender 持对 (x_0, x_1)，receiver 持
//    (r_i, x_{r_i})——标准随机 OT 关联（SPDZ 类物料的消费形态）。
// 2. **chosen-choice transfer（在线 flip-bit derandomization，
//    Beimel-Ostrovsky-Wray 型）**：receiver 发 d_i = c_i ⊕ r_i（m 字节，
//    r_i 逐坐标均匀 ⟹ d_i 与 c_i 统计独立）；sender 发
//    y_b^i = m_{b⊕d_i}^i ⊕ H(i, q_i ⊕ b·s)；receiver 掩码选择 y_{r_i}，
//    m_{c_i} = y_{r_i} ⊕ H(i, t_i)（r_i⊕d_i = c_i）。
//
// ============ 通信量（§2.3 验证口径，测试打印实测数字） ============
// 离线：C+PK（κ×256B×2）两协议相同；e 帧：IKNP κ×2×ceil(m'/8)（线性于 m）
// vs LS-IKNP **κ×2×16B = 4KB 恒定**。m=1000：38,144B → 4,096B（9.3×）；
// m=10^5 时 >300×（渐近 O(κ) vs O(κ·m'/8)——"1~2 个数量级"在
// m ≥ 10^4 时兑现，报告如实给全数字含 DH 帧固定的部分）。
// 在线：模式 1 零通信；模式 2 = m 字节（d）+ m×32B（y）≈ IKNP（m×32B）。
//
// ============ 局限（如实声明——降级为"实验性"的依据） ============
// 1. **r 落在公开 κ 维子空间 image(A)**：raw correlate 模式无泄漏面
//    （r 不出本方）；**模式 2 的 d 帧公开 c ⊕ r 后，c 被约束在公开
//    陪集 d ⊕ image(A)**——逐坐标 d_i 与 c_i 统计独立（逐 OT 语义
//    安全），但**联合分布泄漏**：结构化 choice 向量（如稀疏向量）
//    可被 sender 经子空间成员测试精确定位。IKNP（r 全熵）无此面。
//    **模式 2 仅用于对拍/实验，生产 choice 隐私敏感场景用 IKNP 或
//    模式 1**。信息论下界注记：m > κ 的 chosen-choice OT 不可能以
//    O(κ) 离线通信实现（choice 只能经通信或 base 熵进入）——这是
//    silent OT 文献的产品是随机 choice 关联的原因。
// 2. **KOS 检出强度**：线性化后检出概率分析按 IKNP KOS 类比推导
//    （κ-bit t_sum 约束），未经文献核对（NCS 网络封锁）——篡改检出
//    路径有测试覆盖。
// 3. A 行零概率 2^{-128}（零行 ⟹ 该 r_i 恒 0 ⟹ 模式 2 该位 d_i=c_i
//    泄漏 c_i）——公开密钥派生下为固定事件，概率可忽略，未逐一验证。
//
// ============ 接口（纯缓冲区 API，与 iknp.h 同模式；零上层依赖） ============
//   帧 1（recv→send）：C frame（κ×256B）；
//   帧 2（send→recv）：PK frame（κ×256B）；
//   帧 3（recv→send）：e frame（κ×2×16B = 4KB 恒定——离线通信核心）；
//   帧 4（send→recv）：χ frame（m' 字节 0/1）；
//   帧 5（recv→send）：check frame（17B：t_sum 16B + r_sum 1B）；
//   [模式 2 在线] 帧 6（recv→send）：d frame（m 字节）；
//   [模式 2 在线] 帧 7（send→recv）：y frame（m×2×16B，同 IKNP）。
//   [模式 1 在线] 无帧——关联两端本地派生。
//
// 秘密存储（§4.2）：σ/r_base/s/T_base/Q_base 一律 SecretVec；随机性
// （§4.3）：Prg（A 矩阵为公开结构派生，非秘密随机性——公开密钥 PRF，
// 注记见 .cpp）。
//
// CT 标注（§4.1）：掩码路径（payload 对构造、e 选择、transfer、open、
// flip 导出）为 SCL_CT 函数（ct-inventory 登记）。
#ifndef SHAREA_CRYPTO_OT_SILENT_OT_H_
#define SHAREA_CRYPTO_OT_SILENT_OT_H_

#include <cstddef>
#include <cstdint>

#include "crypto/ot/base_ot.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::ot {

// κ = base 行数 = 列宽（与 IKNP 同族参数）。
inline constexpr std::size_t kSilentKappa = 128;
// Base OT payload 恒定宽（T_base 列 = κ-bit = 16B；r_base 同宽）。
inline constexpr std::size_t kSilentSeedBytes = 16;
// KOS 校验行（κ+64，与 IKNP 相同强度口径）。
inline constexpr std::size_t kSilentCheckRows = kSilentKappa + 64;
// OT payload 宽（16B，掩码 = 单 AES 块）。
inline constexpr std::size_t kSilentMsgBytes = 16;
// e frame 恒定长（κ×2×16B——离线通信核心，与 m 无关）。
inline constexpr std::size_t kSilentEFrameBytes = kSilentKappa * 2 * kSilentSeedBytes;
// KOS check frame 长（t_sum 16 + r_sum 1）。
inline constexpr std::size_t kSilentCheckFrameBytes = kSilentMsgBytes + 1;
// m 上界（资源护栏：A 行派生 PRF 调用数上界；协议本身无界）。
inline constexpr std::size_t kSilentMaxOt = 1 << 20;

// ---- 扩张矩阵 A（公开；两端独立派生一致）----
// A_{i,k} = bit k（LSB-first）of AES_{K_A}(0x53||LE64(i)||0x00×7)，
// K_A 为本模块内置公开常量密钥（公开结构派生——非秘密随机性，§4.3
// 注记：A 是协议公开参数，其"随机外观"仅用于行的稠密性，不承载秘密）。
// 输出 a_row：16B（κ-bit 行）。
void silent_a_row(std::uint64_t i, std::uint8_t* a_row16) noexcept;

// ---- 离线 sender（消息方；秘密：s；Base OT 后持 Q_base 行）----
class SilentOtSender {
 public:
  SilentOtSender() noexcept;
  ~SilentOtSender() = default;
  SilentOtSender(const SilentOtSender&) = delete;
  SilentOtSender& operator=(const SilentOtSender&) = delete;
  SilentOtSender(SilentOtSender&&) noexcept = default;
  SilentOtSender& operator=(SilentOtSender&&) noexcept = default;

  // 帧 2（Base OT choice 方：生成 s；对每个 C_j 产 PK_j）。num_ot = m。
  [[nodiscard]] Status base_ot_step1(const std::uint8_t* c_frame, std::size_t num_ot,
                                     std::uint8_t* pk_frame);

  // 帧 3（解 e_frame：κ 对 16B payload → Q_base（κ 行 × 16B，行存储））。
  [[nodiscard]] Status base_ot_step2(const std::uint8_t* e_frame);

  // 帧 4：生成 χ（m' 字节 0/1；Prg）。
  [[nodiscard]] Status kos_make_chi(std::uint8_t* chi_frame);

  // 帧 5 校验：⊕_{k:w_k} q_base_k ==? t_sum ⊕ r_sum·s（w = χᵀ·A）。
  // 失败返回 kVerificationFailed（消息不含值差，§4.8）。
  [[nodiscard]] Status kos_verify(const std::uint8_t* check_frame);

  // 模式 1（raw correlate，零在线通信）：sender 侧关联对
  // x_b^i = H(i, q_i ⊕ b·s)（本地派生；q_i = A-行加权和 of Q_base）。
  // 输出 x_frame：m×2×16B（i 行 b 列布局，同 y frame 布局）。
  [[nodiscard]] Status correlation_pads(std::uint8_t* x_frame);

  // 模式 2（chosen transfer，在线）：y_b^i = m_{b⊕d_i}^i ⊕ H(i, q_i ⊕ b·s)。
  // d_frame：m 字节（receiver 的 flip 帧，公开值）。
  [[nodiscard]] Status transfer(const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                                const std::uint8_t* d_frame, std::uint8_t* y_frame);

  std::size_t num_ot() const noexcept { return m_num_ot; }
  std::size_t mprime() const noexcept { return m_mprime; }

 private:
  std::size_t m_num_ot = 0;
  std::size_t m_mprime = 0;
  sharea::SecretVec m_s;     // s ∈ {0,1}^κ（16B）
  sharea::SecretVec m_qbase;  // Q_base（κ 行 × 16B）
  sharea::SecretVec m_chi;   // χ（m' 字节 0/1）
  std::vector<NpReceiver> m_np_base;
  bool m_have_q = false;
};

// ---- 离线 receiver（choice 方；秘密：σ、T_base、r_base）----
class SilentOtReceiver {
 public:
  SilentOtReceiver() noexcept;
  ~SilentOtReceiver() = default;
  SilentOtReceiver(const SilentOtReceiver&) = delete;
  SilentOtReceiver& operator=(const SilentOtReceiver&) = delete;
  SilentOtReceiver(SilentOtReceiver&&) noexcept = default;
  SilentOtReceiver& operator=(SilentOtReceiver&&) noexcept = default;

  // 帧 1（Base OT payload 方：生成 σ、T_base（σ 的 AES-PRF 展开）、
  // r_base；产 κ 个 C）。choice 不在此注入（r 随机——silent 主产品；
  // chosen 模式经在线 flip 帧）。
  [[nodiscard]] Status base_ot_step1(std::size_t num_ot, std::uint8_t* c_frame);

  // 帧 3：payload 对 (T_base_{*,j}, T_base_{*,j} ⊕ r_base) → e_frame
  // （κ×2×16B 恒定）。
  [[nodiscard]] Status base_ot_step2(const std::uint8_t* pk_frame, std::uint8_t* e_frame);

  // 帧 5（输入 χ 帧）：t_sum = ⊕_{k:w_k} t_base_k、
  // r_sum = ⊕_{k:w_k} r_base_k → check_frame（w = χᵀ·A，本地算）。
  [[nodiscard]] Status kos_check(const std::uint8_t* chi_frame, std::uint8_t* check_frame);

  // 模式 2 在线帧 6：d_i = c_i ⊕ r_i → d_frame（m 字节）。
  // choices：m 字节（每字节 0/1）。CT 注记见 .cpp（r_i 掩码累加）。
  [[nodiscard]] Status online_make_flip(const std::uint8_t* choices, std::uint8_t* d_frame);

  // 模式 1（raw correlate）：receiver 侧 (r_i, x_r^i = H(i, t_i))。
  // 输出 r_out：m 字节 0/1；pads_out：m×16B。
  [[nodiscard]] Status correlation_out(std::uint8_t* r_out, std::uint8_t* pads_out);

  // 模式 2 在线帧 7（输入 y 帧）：m_{c_i} = y_{r_i} ⊕ H(i, t_i) → out
  // （m×16B；y_{r_i} 掩码选择，无 if(r_i)）。
  [[nodiscard]] Status open(const std::uint8_t* y_frame, std::uint8_t* out);

  std::size_t num_ot() const noexcept { return m_num_ot; }
  std::size_t mprime() const noexcept { return m_mprime; }

 private:
  std::size_t m_num_ot = 0;
  std::size_t m_mprime = 0;
  sharea::SecretVec m_seed;    // σ ∈ {0,1}^128（T_base 种子）
  sharea::SecretVec m_tbase;   // T_base（κ 行 × 16B，行存储）
  sharea::SecretVec m_rbase;   // r_base ∈ {0,1}^κ（16B，LSB-first）
  sharea::SecretVec m_t;       // T 全 m' 行（A·T_base 线性展开，行存储 16B/行）
  sharea::SecretVec m_r;       // r ∈ {0,1}^{m'}（A·r_base，LSB-first ceil(m'/8)B）
  sharea::SecretVec m_chi;     // χ 副本
  std::vector<NpSender> m_np_base;
};

// ---- 单进程联合入口（sim/测试；两侧同帧交换，无网络）----
// chosen 模式端到端：choices（m 字节 0/1）；out_mb = m_{c_i}（m×16B）。
[[nodiscard]] Status silent_ot_joint_ot(const std::uint8_t* choices, std::size_t num_ot,
                                        const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                                        std::uint8_t* out_mb);

// raw correlate 模式联合（测试用）：sender 关联对 x_frame（m×2×16B）、
// receiver (r_out m 字节, pads_out m×16B)。语义：pads_out[i] == x_frame
// 的 r_out[i] 槽位（OT 关联正确性——测试断言）。
[[nodiscard]] Status silent_ot_joint_correlate(std::size_t num_ot, std::uint8_t* x_frame,
                                               std::uint8_t* r_out, std::uint8_t* pads_out);

}  // namespace sharea::crypto::ot

#endif  // SHAREA_CRYPTO_OT_SILENT_OT_H_
