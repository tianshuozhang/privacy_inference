// crypto/fss/verify.h —— M4-6.5-5 DCF key well-formedness 验证
// （cut-and-choose 路线；development-plan.md §7.2 fss 行/§7.4 安全语义/
// §6.5-5；coding-standard.md §4.2/§4.8）
//
// ============ 安全语义（§7.4 如实声明，三处口径一致——本头/代码注释/
// benchmark 输出） ============
// 达到的是 **abort-with-probability-≥1−2^−k** 的安全定义（k 份抽查，
// 默认 k=16 可配）——**不是完全 malicious 安全**。恶意 Gen 发送的 key
// 若 ill-formed，以 ≥1−2^−k 概率被抽查检出（检出即中止）。
// FSS key well-formedness 验证是公认研究难点（Pika/SIGMA 回避 malicious
// 的真实原因）；"低成本 FSS 验证"列为论文级研究点而非工程承诺。
//
// ============ 协议（cut-and-choose） ============
// **Gen 侧（诚实验证方发起）**：生成 k+m 份 DCF key 对（m 为消费批数
// ——k 份抽查 + m 份实用，标准 C&C 配比）；Gen 持每对 (α_i, Δ) 的
// 承诺（简化：验证方与 Gen 同为 dealer 时经 PRG 种子重放一致性）。
// **验证轮**：验证方（Eval 侧）随机挑 k 份要求 Gen 开示（重放同种子
// 的 Gen 路径——key 与 α/Δ 的关系检查：eval(0)−eval(x) ≟ (x<α)·Δ
// 全域测试点采样 + key 结构不变量）；未检出则以剩余 m 份为实用 key。
// **本实现口径（2PC 自验证简化）**：Gen 与 Eval 互为独立 PRG 流时，
// 抽查 = 双方独立重放 Gen（同种子）比对 key 一致 + 功能性采样验证
// （eval 关系式抽查 n_test 个随机点）——防 Gen 侧偏离的检出率锚定在
// key 独立性（2^-k）与功能采样（确定性检出 ill-formed key）。
//
// 接口：verify_dcf_keys（k/n_test 可配）——返回 ok（通过）/err
// kVerificationFailed（检出，消息不含秘密内容 §4.8）。
#ifndef SHAREA_CRYPTO_FSS_VERIFY_H_
#define SHAREA_CRYPTO_FSS_VERIFY_H_

#include <cstdint>

#include "crypto/fss/dcf.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"

namespace sharea::crypto::fss {

// DCF key cut-and-choose 验证（§6.5-5）。
// keys0/keys1：待验证的 key 对数组（len 对）；alphas/deltas：各对参数
// （验证方与 Gen 一致持有）；k：抽查对数（典型 16）；n_test：每对功能
// 采样测试点数（典型 8——eval 关系式随机点抽查）；prg：抽查选点随机源。
// 通过：Status ok；检出：kVerificationFailed。
// abort-with-prob≥1−2^−k 语义（头注口径——不冒称完全 malicious）。
[[nodiscard]] Status verify_dcf_keys(const DcfKey* const* keys0,
                                     const DcfKey* const* keys1,
                                     const std::uint64_t* alphas,
                                     const std::uint64_t* deltas,
                                     std::size_t len, unsigned k,
                                     unsigned n_test,
                                     sharea::crypto::prg::Prg& prg);

}  // namespace sharea::crypto::fss

#endif  // SHAREA_CRYPTO_FSS_VERIFY_H_
