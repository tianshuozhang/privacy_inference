// crypto/fss/dcf.h —— 分布式比较函数 DCF（development-plan.md §2.2、§6.1-6；
// coding-standard.md §4.1 eval 全系 CT、§4.2、§4.7 双视角）
//
// 职责宪章（§5.2）：crypto/fss 的 DPF/DCF Gen/Eval——**不知道 ReLU 是什么**。
//
// ============ 功能定义（FSS 核心安全定义的功能面） ============
// dcf_gen(α, Δ) → (key0, key1)；dcf_eval(b, key_b, x) → 环份额，满足
//   dcf_eval(0, key0, x) − dcf_eval(1, key1, x) ≡ Δ·[x < α]  (mod 2^64)。
//
// ============ 构造（GGM 满域树，64 层；本库自推参考实现） ============
// PRG₂：expand(s) = (L, R)：L = AES_{s}(0^16)，R = AES_{s}(0x01‖0^15)。
// 每层校正字（方向索引——Eval 按 x_i 选择，x_i 是 Eval 已知量）：
//   (V_L, V_R ∈ {0,1}^128 种子校正；c_L, c_R ∈ {0,1} 控制位校正；
//    W_L, W_R ∈ Z_{2^64} 输出校正)。
// 状态 (s_b, t_b)；α 路径不变量：t0 ⊕ t1 = 1；s0 ⊕ s1 = D（根种子差，恒定）。
// Eval 层 i（d = x 的 bit 63-i，MSB-first；全程掩码算术——CT）：
//   (L, R) = expand(s_b)；raw = child_d（掩码选择）；
//   s' = raw ⊕ (t·V_d)（种子校正）；t' = LSB(raw) ⊕ (t·c_d)（控制位校正）；
//   acc += Convert(s') + W_d·t   （**贡献用前一层 t**——构造关键）；
//   状态 ← (s', t')。
// Gen 沿 α 路径逐层（keep = α_i 方向、lose = ¬α_i 方向）：
//   V_keep = keep0 ⊕ keep1 ⊕ D（维持 α 路径种子差 = D；D 未知于双方——
//            单方密钥无法重构对端状态）；
//   V_lose = lose0 ⊕ lose1（**偏差层种子同步**：偏离 α 路径后双方状态
//            相同 ⇒ 后续层贡献全部抵消——对任意 x 路径成立的关键）；
//   c_keep = LSB(keep0) ⊕ LSB(keep1) ⊕ 1（t 差维持 1）；
//   c_lose = LSB(lose0) ⊕ LSB(lose1)（t 同步——偏差后控制位一致）；
//   W_keep = ±(Conv(s0') − Conv(s1'))（on-path 层贡献差配平到 0）；
//   W_lose = ±Δ·[α_i = 1]（偏差层贡献差配平到 Δ·[α_i=1]——比较函数的
//            逐层分解：[x<α] = Σ_i [前缀相等][x_i=0][α_i=1]，唯一分解层
//            即 x 的首次偏差层）。
// 正确性（逐 case 验证，tests/fss_test.cc 三重测试兜底）：
//   - on-path 层（x_i = α_i）：贡献差 = C_k + W_keep·(t0−t1) = 0 ✓；
//   - 偏差层 k（x_k ≠ α_k）：种子/控制位同步后 Conv 差 = 0，贡献差 =
//     W_lose·(t0−t1) = Δ·[α_k=1]（x_k=0 时 [x<α]=1）✓；
//   - 偏差后层（> k）：双方状态相同 ⇒ 全部贡献差 = 0 ✓；
//   - x = α（无偏差）：全 on-path，差 = 0 = Δ·[α<α] ✓。
//
// ============ ⚠ 已知隐私局限（M1 债务，如实声明） ============
// 本自推构造的 W_lose ∈ {0, ±Δ}：当 Δ 公开（DReLU 的 Δ=2^63 场景）时，
// 持钥方可逐层识别 lose 侧字（∈ {0,±Δ} 的小集合）⇒ **逐层泄露 α_i**
// （功能正确性不受影响；泄露的是 key 对 α 的隐私性——不满足 FSS 的
// 函数隐私定义）。成因：无法获取 eprint 2018/707 标准构造全文（外网封锁），
// 自推构造中"偏差层同步"与"Δ 注入"的结构性冲突。
// **修复前本 DCF 仅可用于功能验证/对拍/测试，不得用于生产隐私场景**；
// M2 以标准构造（或文献式双 Convert 符号结构）重写 Gen（Eval 接口不变，
// 调用方无感）。登记于 PROGRESS.md 债务项。
//
// ============ 实现决策（P6 先正确性） ============
// - 参考实现式逐层展开（无优化；优化 M2 做）；
// - Eval 输入 x 是**秘密**：SCL_CT 全系标注（§4.1）——层循环的方向选择
//   （raw/V_d/c_d/W_d 按 x_i 选择）全部掩码算术（无 if(x_i)/无按秘密
//   寻址——coding-standard §4.1 写法规则逐条落实，见 .cpp）；
// - key 存储（§4.2）：SecretVec（析构自动清零）。
//
// ============ 双视角（coding-standard §4.7） ============
// dcf_gen（Gen 侧）与 dcf_eval（Eval 侧）分别独立单测 + 联合一致性
// （PBT 1000 随机 (α, x, Δ) + 16-bit 全遍历 65536 点 + 边界 case）。
//
// ============ 测试对拍口径（任务书 B-3 降级记录） ============
// MP-SPDZ 交叉对拍：NCS 无 MP-SPDZ 且无外网（仅华为 PyPI 镜像）——
// 降级为 16-bit 全遍历 + 随机大域 PBT（PROGRESS.md 债务项记录）。
#ifndef SHAREA_CRYPTO_FSS_DCF_H_
#define SHAREA_CRYPTO_FSS_DCF_H_

#include <cstddef>
#include <cstdint>

#include "crypto/prg/prg.h"  // SCL_CT_ANNOTATE 宏
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::fss {

// DCF 域宽（64-bit 输入域，Z_{2^64} 输出环）。
inline constexpr std::size_t kDcfBits = 64;
// 每层校正字字数：V_L(2) + V_R(2) + c_L|c_R(1) + W_L(1) + W_R(1) = 7。
inline constexpr std::size_t kDcfLayerWords = 7;

// DCF key（一方一份；SecretVec 载荷，析构清零）。
// 布局（uint64 元素序列，详见 .cpp 常量）：
//   [0]           party bit（0/1）
//   [1..2]        根种子（16B）
//   [3]           初始控制位 t_init（Gen 保证 t0_init ⊕ t1_init = 1）
//   每层 i（0..63）：基址 4 + i*7：
//     +0..+1       V_L（16B）
//     +2..+3       V_R（16B）
//     +4           c_L | c_R<<8
//     +5           W_L
//     +6           W_R
//   [末]          输出随机化字 R_b（R_0 + R_1 ≡ 0）
class DcfKey {
public:
  DcfKey() noexcept = default;
  ~DcfKey() = default;
  DcfKey(const DcfKey&) = delete;
  DcfKey& operator=(const DcfKey&) = delete;
  DcfKey(DcfKey&&) noexcept = default;
  DcfKey& operator=(DcfKey&&) noexcept = default;

  explicit DcfKey(sharea::SecretVec&& words) noexcept : m_words(std::move(words)) {}

  const sharea::SecretVec& words() const noexcept { return m_words; }
  sharea::SecretVec take_words() noexcept { return std::move(m_words); }
  std::uint8_t party() const noexcept {
    return m_words.empty() ? 0xFFu : static_cast<std::uint8_t>(m_words[0] & 1u);
  }

private:
  sharea::SecretVec m_words;
};

// key 序列化字数（两份 key 同长；供调用方分配）。
inline constexpr std::size_t dcf_key_words() noexcept {
  return 4 + kDcfBits * kDcfLayerWords + 1;
}

// DCF Gen（Gen 侧；双视角之一）。
// alpha：比较点；delta：输出环差（如 DReLU 语义的 2^63）；
// prg：随机性来源（唯一合法随机源，§4.3）；
// 输出：key0/key1（两份，双方各持一份）。
// ⚠ 已知隐私局限（头注"M1 债务"）：Δ 公开时持钥方可逐层恢复 α_i——
// 修复前仅限功能验证用途。
[[nodiscard]] Status dcf_gen(std::uint64_t alpha, std::uint64_t delta,
                             sharea::crypto::prg::Prg& prg, DcfKey* key0, DcfKey* key1);

/// SCL_CT: DCF Eval（Eval 侧；coding-standard §4.1：fss eval 全系 CT）。
/// 输入 x 为秘密数据，本函数整体常量时间：层方向选择（raw/V_d/c_d/W_d）
/// 全部掩码算术；无 if(secret)/array[secret]/短路（§4.1 写法规则）。
/// 审查要求：ct-grind 跟踪（tests/ct/ 用例 M2 落地时登记）；dudect 抽样。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
std::uint64_t dcf_eval(const DcfKey& key, std::uint64_t x) noexcept;

/// SCL_CT: DCF Eval（零拷贝字视图版；M2-6.3-9 性能优化）。
/// key_words 指向 dcf_key_words() 个 uint64_t（布局同 DcfKey::words()）；
/// 调用方（如 relu_fss 的批量 eval）直接传物料缓冲区内的 key 段指针，
/// 避免 DcfKey 构造时的 SecretVec 深拷贝（M1 逐元素构造瓶颈）。
/// CT 语义与 dcf_eval 完全一致（方向选择全掩码算术）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
std::uint64_t dcf_eval_words(const std::uint64_t* key_words,
                             std::uint64_t x) noexcept;

}  // namespace sharea::crypto::fss

#endif  // SHAREA_CRYPTO_FSS_DCF_H_
