// crypto/he/he_bfv.h —— SEAL BFV 封装层（development-plan.md §6.3-2、§2.3
// "HE 封装 SEAL，不自研 NTT"；coding-standard.md 全部适用条款）
//
// ============ 打包方案定稿（M2 正确性优先版；报告记录） ============
// **系数打包 + 列距分离（gap packing），非 BatchEncoder slot 打包，无旋转**：
// - x 的一行（K 个元素）作为明文多项式低 K 个系数加密（一行一密文）；
// - W 第 j 列编码为明文多项式：系数放在指数 [j·G, j·G+K)（G = 2K 列距），
//   指数 j·G+k 处放 W[K-1-k][j]（列反转）——与 x 行（指数 [0,K)）的卷积
//   **对角对齐**：x_k · W[k][j] 在指数 j·G+K-1 相遇，且该指数处仅有
//   对角项贡献（其他 (p,q) 组合 p+q = j·G+K-1 且 q ∈ [jG, jG+K) 强制
//   p = K-1-(q-jG) 唯一对应对角元素）——**NCS 探针实证**（单列 K-1 位取到
//   精确内积）；
// - **列距 G=2K 防混叠**：列 j 的卷积尾跨 [jG, jG+2K-2) ⊂ [jG, (j+1)G)
//   ——相邻列贡献区间互不重叠（探针实证：无列距的单密文多列累加方案
//   尾混叠，got≠expect——已废弃）；
// - 单密文列数上限 max_columns = (N-K)/(2K)——超出部分经**列分批**
//   （column_batches：N 列拆 ceil(N/max_columns) 个结果密文，批宽一致）；
// - **不用 BatchEncoder/旋转（galois keys 不生成）**：slot 打包要求
//   plain modulus 为素数且 t ≡ 1 (mod 2N)——与 2 的幂 t（见下）互斥；
//   Cheetah 对角线打包（每行 1 密文 + logK 次旋转）是 M3 优化路径。
//
// ============ 定点/截断/份额语义设计定稿（任务书"设计定稿点"） ============
// - **plain_modulus 为 2 的幂（t = 2^Tp），值域有界 + 无回绕保证**：
//   BFV 系数运算 mod t 是**整数运算**（探针实证：mod-t 回绕精确——
//   解密 ≡ 整数和 mod t）。t=2^64 不可表示（SEAL Modulus < 2^61；
//   t=2^60 params 拒绝，t=2^56 为 N=8192 实测上限），故 Z_64 份额精确
//   语义经**值域无回绕设计**达成：
//     1. x/W 为有界定点值（|x_k|, |W| < 2^V）→ 内积整数 |Σ| ≤ K·2^(2V)
//        = base（choose_plain_bits 契约：2V = Tp - 2 - ceil(log2 K)）；
//     2. server 加**基偏移掩码** m_j = base + r（r ∈ [0, t - 2·base) 一致
//        随机——掩码 Prg 流 64-bit 字 mod (t-2·base) 采样：t-2·base 与 t 同
//        为 2 的幂（base = K·2^(2V)，K 与 2^(2V) 均可能非 2 幂——**base 为
//        2 的幂当且仅当 K 为 2 的幂**；非 2 幂 K 时 t-2·base 非 2 的幂，
//        mod 采样有 2^-64 阶偏差——安全注记：掩码只需统计隐蔽 p_j，非 2 幂
//        模数下 64-bit 均匀字 mod 采样的偏差 < 2^-40（模数 ≥ 2^31 时），
//        可忽略；M3 若需精确一致采样换拒绝采样）；单掩码明文一次加密，
//        峰位打包）于每个峰系数。**无回绕/
//        份额正确性（NCS 探针 7 variant B 实证：正/负 Σ 全 OK；无基偏移
//        variant A 负 Σ 处 mod-t 回绕破坏份额——已废弃）**：
//        Σ ≥ 0：p_j = Σ + m_j < base + (t - 2·base) = t - base < t（不回绕）；
//        Σ < 0：峰编码 = t + Σ，p_j = (t + Σ + m_j) mod t = Σ + base + r
//          ∈ (0, t)（回绕恰消去 t；Σ > -base）；
//        两种情形 p_j - m_j = Σ（Z64 精确整数等式）；
//     3. 解密值 = 精确整数 p_j（Z64 环元素，< 2^Tp < 2^64）；
//     4. 份额：y_client = p_j、y_server = −m_j（mod 2^64）→ Σ份额 = Σ =
//        x·W **精确**（Z64 域）。掩码同时承担 y 的 server 侧份额（server
//        对 y 无信息：p_j 掩盖 Σ）。
// - **截断不在 HE 域内做**：BFV 乘法是整数乘；输出 share 回 Z_64 域后由
//   调用链 trunc_share 截断（与 matmul_ot 同一语义——链上 y 的定点值 =
//   x·W/2^s，调用链负责截断）。
// - **Tp 与 K/值域联动**（choose_plain_bits）：Tp ≥ ceil(log2(K)) + 2V + 2；
//   Tp 实测域 (32, 56]（t=2^56/N=8192 与 t=2^45/N=16384 探针通过；t=2^60
//   params 拒绝）。**N 与 Tp 联动**：Tp ≤ 40 → N=8192、Tp ∈ (40,56] →
//   N=16384。噪声预算实测（tc128）：N=8192 t=2^40 K=1024 预算 84；
//   N=16384 t=2^56 K=1024 预算 270；M2 测试/基准数据（V=20 域）噪声
//   消耗远小于最坏探针值（t/4 系数）。
//
// 依赖方向（§5.1-3）：crypto 零上层依赖——本头只 include 标准库、utils、
// 第三方 SEAL（<seal/...>）。不 include share/ops/runtime/api 任何头
// （check-deps 规则 1）；密文/密钥线上传输由 ops/backends/he 经 Buffer
// 序列化（本层提供 save/load 字节缓冲封装）。
//
// 随机源契约（coding-standard §4.3）：协议随机性（掩码 m_j）唯一来源 =
// Prg（AES-CTR CSPRNG）——种子 16 字节由调用方给定（client keygen 处
// 生成、与公钥同步到 server），流由本层 Prg 推进（行序确定性）。SEAL
// 加密内部的随机性（BFV 公钥加密的加密随机数）是 SEAL Encryptor 的
// 密码学内部件（与 Prg 同级的第三方 CSPRNG）——**加密随机数 ≠ 掩码
// 随机数**：前者由 SEAL 内部熵源生成（密文语义安全必需），后者
// 是份额语义随机性（必须 Prg——两侧确定性重生成）。本层自身不调用
// 任何被禁随机源（check-random 全绿）。
//
// 异常边界（§3 的 SEAL 例外，如实声明）：SEAL 头文件的内联函数本身使用
// throw（seal/util/common.h 等）——**包含 <seal/seal.h> 的 TU 无法在
// -fno-exceptions 下编译**（NCS 实测）。故 crypto/he 的 TU（及 include
// 本头的 TU）显式启用异常编译（CMake 源文件级 -fexceptions；coding-
// standard §3 crypto/ -fno-exceptions 的 SEAL 边界例外——第三方头文件
// 约束所致，非本层代码 throw）。**SEAL 异常不穿越本层**：全部 SEAL
// 调用收口于 .cpp 的 try/catch 转 Result 错误（消息只含公开上下文 §4.8；
// 本层自身无 throw 语句）；不 catch(...)——未知异常 std::terminate 更安全
// （SEAL 只抛 std::exception 家族）。
//
// CT 声明（§4.1）：无 CT 标注函数（SEAL 密文运算不含秘密相关分支；本层
// 分支仅作用于公开 shape/参数；ct-inventory 不新增条目）。
#ifndef SHAREA_CRYPTO_HE_HE_BFV_H_
#define SHAREA_CRYPTO_HE_HE_BFV_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "utils/result.h"
#include "utils/secure_wipe.h"

#include <seal/seal.h>

namespace sharea::crypto::he {

// ---- 域参数 ----
struct HeParams {
  std::size_t poly_degree = 8192;  // N（Tp ≤ 40 → 8192、Tp ∈ (40,56] → 16384）
  unsigned plain_bits = 40;        // Tp：t = 2^Tp（2 的幂；域 (32,56]）
  std::size_t k_row = 0;           // K（单密文打包的行宽）

  [[nodiscard]] bool valid() const noexcept;
};

// plain modulus 位数选择器（K 与值域联动）。
// val_bits：x/W 定点值幅值位宽（|x|,|W| < 2^val_bits）。
// 依据：Tp ≥ ceil(log2(K)) + 2·val_bits + 2（内积累加 + 掩码域裕量）。
[[nodiscard]] Result<unsigned> choose_plain_bits(std::size_t k, unsigned val_bits);

// ceil(log2(k)（k ≥ 1）：内积项数 K 的增长位数（公开纯函数，选择器与掩码
// base 推导共用同一口径——非 2 幂 K 下 "kk>1 逐位右移" 版本少 1 位（审计修复）。
[[nodiscard]] unsigned ceil_log2_k(std::size_t k) noexcept;

// 参数选择器主入口：K + val_bits → HeParams（Tp + N 联动映射）。
[[nodiscard]] Result<HeParams> choose_params(std::size_t k, unsigned val_bits);

// 单密文（单批）可承载的列数上限（列距布局：cols·2K + K ≤ N）。
inline std::size_t max_columns(const HeParams& p) noexcept {
  return p.poly_degree >= p.k_row ? (p.poly_degree - p.k_row) / (2 * p.k_row) : 0;
}

// 列分批布局（公开纯函数——后端与 client 两侧共享同一分批决策）：
// n 列拆 batches 个结果密文，批宽一致（≤ max_columns；batches ≥ 1）。
struct ColumnBatchPlan {
  std::size_t batches = 1;  // 结果密文数/行
  std::size_t cols = 0;     // 每批列数（末批可窄——统一批宽下 cols 恒定）
};
[[nodiscard]] ColumnBatchPlan plan_columns(const HeParams& p, std::size_t n_cols);

// ---- 传输态密文/密钥字节（SEAL save/load；compr_mode none——未压缩字节
// 数如实入基准，压缩 M3 评估）----
using HeBytes = std::vector<std::uint8_t>;

// ---- HeContext：一方持有的 HE 域上下文 ----
//
// 角色：client（keygen：sk/pk/enc/dec；输入加密 + 结果解密）、
// server（from_public_only：pk/enc/eval；同态乘 + 掩码密文）。
// **线程契约**：一个实例属一方的一个调用线程（SEAL 对象非线程安全）。
// 安全注记（§4.2）：sk 存储在 SEAL 自有内存池（本层不可控）——sk 残余
// 风险与 core dump 风险同级（§4.6 如实声明，不冒称安全擦除）。
class HeContext {
 public:
  HeContext() noexcept = default;
  ~HeContext() = default;
  HeContext(const HeContext&) = delete;
  HeContext& operator=(const HeContext&) = delete;
  HeContext(HeContext&&) noexcept = default;
  HeContext& operator=(HeContext&&) noexcept = default;

  // client 侧：密钥生成（sk/pk + 全对象构造）。
  // mask_prg_seed：server 侧掩码随机性的种子（16 字节——server 侧经
  // set_mask_seed 恢复同一 Prg 流：掩码明文 m_j 本地可重生成，线上零掩码
  // 传输（M2 带宽优化：n 掩码 ≈ 8n 字节省略）；种子是秘密（SecretBuffer，
  // 线上密文域传输不适用——本 seed 走调用方安全信道，M2 sim 内部传递、
  // TcpChannel 明文 TCP 同域——安全信道接入 M3 评估，头注如实声明）。
  [[nodiscard]] Status keygen(const HeParams& params,
                              const std::uint8_t* mask_prg_seed = nullptr);

  // server 侧：公开参数 + client 公钥字节构造（无 sk/dec）。
  // mask_prg_seed：与 client keygen 同一种子（恢复掩码 Prg 流）。
  [[nodiscard]] Status from_public_only(const HeParams& params, const HeBytes& pk_bytes,
                                         const std::uint8_t* mask_prg_seed = nullptr);

  // 公钥导出（client → server 线上传输）。
  [[nodiscard]] Result<HeBytes> export_public_key() const;

  // ---- 加密（client）----
  // x 一行（K 个有界定点值，int64 有符号）→ 密文字节。
  [[nodiscard]] Result<HeBytes> encrypt_row(const std::int64_t* row, std::size_t k);

  // ---- 同态计算（server）----
  // 单行密文 × W（K×n_cols 行主序有界 int64）→ 批数个结果密文（每批
  // plan_columns 的批宽；密文序 = 批序）+ 掩码份额（n_cols 元素 Z64 环
  // 元素 −m_j，批间拼接序）。掩码随机性：mask_seed 指定的 Prg 流
  // （每行调用推进 2·n_cols 字——行间流推进，多行 matmul 各行掩码独立）。
  [[nodiscard]] Status matmul_row(const HeBytes& ct_row, const std::int64_t* w,
                                  std::size_t k, std::size_t n_cols,
                                  const std::uint8_t* mask_seed,
                                  std::vector<HeBytes>* out_cts,
                                  std::vector<std::uint64_t>* out_mask_share);

  // ---- 解密（client）----
  // 批序密文 → 全行 n_cols 个精确整数内积（Z64 环元素 y_client = p_j）。
  // p_j = Σ + m_j（含掩码——server 份额 = <x>_s·W − m_j 抵消，见头注份额
  // 等式）。本函数返回 p_j（不消除掩码）：掩码消除由 server 侧 mask_share
  // 在份额合成时抵消（server 份额 = 本地积 − m_j；总和 = p_j + 本地积 − m_j
  // = Σ + 本地积 = x·W ✓）。mask_seed 参数保留供未来 M3 优化（本地掩码
  // 消除省 server mask_share 上行——当前 mask_share 已在 server 侧计入）。
  [[nodiscard]] Result<std::vector<std::uint64_t>> decrypt_row(
      const std::vector<HeBytes>& ct_batches, std::size_t n_cols,
      const std::uint8_t* mask_seed);

  const HeParams& params() const noexcept { return m_params; }
  bool has_secret_key() const noexcept { return m_has_sk; }

 private:
  HeParams m_params;
  bool m_has_sk = false;
  SecureBuffer<std::uint8_t, 16> m_mask_seed;  // 掩码 Prg 种子（秘密，§4.2）
  std::unique_ptr<seal::SEALContext> m_ctx;
  std::unique_ptr<seal::PublicKey> m_pk;
  std::unique_ptr<seal::SecretKey> m_sk;
  std::unique_ptr<seal::Encryptor> m_enc;
  std::unique_ptr<seal::Decryptor> m_dec;
  std::unique_ptr<seal::Evaluator> m_eval;
};

}  // namespace sharea::crypto::he

#endif  // SHAREA_CRYPTO_HE_HE_BFV_H_
