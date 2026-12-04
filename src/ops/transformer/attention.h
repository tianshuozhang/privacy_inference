// ops/transformer/attention.h —— SecureAttention 用户 API 壳（M3 定位收尾：
// BERT 完整化的 attention 段；development-plan.md §2.2 Transformer 算子、
// §6.4-5 BERT 层链 attention 化）
//
// ============ 组合路线决策（§5.1-5 横向禁令的兑现，头注强制声明）============
// attention 无新协议逻辑（= 4 次 matmul Beaver + M 次 softmax 的编排）——
// 按 conv 壳先例（conv 经注册表 lookup("matmul") 组合而不 include
// ops/matmul），本壳同路线：经注册表 lookup("matmul"/"softmax") 取子
// kernel 实例编排，**不注册 ("attention", backend) 后端**（后端层是
// "协议×算子组合体"——attention 的密码学全部在 matmul/softmax 既有后端
// 内，编排归壳层，§5.1-5 "算子组合发生在 api/壳层"）。不 include
// ops/matmul/matmul.h、ops/transformer/softmax.h（横向禁令）——bind 载荷
// 布局契约用 conv 同模式：壳侧 static_assert 自查三 uint32 字段与
// MatMulShape 二进制一致（完整布局一致由端到端对拍保证）。
//
// ============ 语义（最小正确版：单头自注意力）============
//   y = softmax(Q·K^T/(√d·2^p))·V，Q = x·Wq、K = x·Wk、V = x·Wv
//   （M = n_tokens 行独立；d_head = d_model 单头——**多头 = 调用方对 x 逐头
//   切片 [M, d_head] 独立调本壳、输出沿特征维拼接**（公开 reshape，无协议
//   开销；M4+ 评估壳内多头展平））。
//
// ============ softmax 入域预缩放推导（头注强制声明——域检查！）============
// softmax-ot 的 Newton 收敛域：输入 ∈ (−1, 0.8)（softmax_ot.h 头注；超域
// 发散为垃圾值无错误码）。attention 的 S = Q·K^T/√d 值域由权重分布决定
// （LN 输出 x O(1) 与 N(0,σ_W) 权重：σ_S ≈ σ_x²·σ_W²·√d——D=768、
// σ_W=0.05 时 σ_S ≈ 1.9 超域）。本壳的公开预缩放组合规则（LayerNorm
// prescale_bits 同思路）：
//   T_raw（Q·K^T 的 matmul 原环积，scale 2s = 28）
//   → U = T_raw·c_p（公开常数环乘，本地 free——AdditiveShare::scale；
//      c_p = round(2^14/(√d·2^p))：1/(√d·2^p) 的定点 14 位量化，运行时按
//      公开参数 d/p 计算（p 的预缩放吸收在 c 的量化中））
//   → S = trunc(U, 28)（scale 14；值 = T/(√d·2^p) 1-ulp 截断语义——
//      U 的 scale 42 → 14）
//   p = prescale_bits（bind 公开参数，∈[0,12]）：T/√d 幅值超 (−1,0.8) 时的
//   额外 2^-p 缩放入域。档位公式（server 侧 W 明文可见可预跑，bert_base
//   prescale tier 同模式）：r = max|T|/√d（明文预跑实测），
//   p = max(0, ceil(log2(r/0.75)))（0.75 = 域上界 0.8 的裕量）。
//   headroom：|T| < 2^18 声明域 → T_raw < 2^46；·c（c < 2^14）→ U < 2^60
//   < 2^62 ✓（trunc 协议 headroom 前置满足）。
// **语义声明（如实）**：softmax 无缩放不变性（仅平移不变）——p > 0 时本壳
// 计算的是 softmax(T/(√d·2^p))·V（softmax 温度 ×2^p），与标准 attention
// softmax(T/√d)·V 存在语义偏差（分布变平趋向 uniform）；p = 0（T/√d 域内）
// 为精确标准 attention。对拍口径：oracle 用**同一缩放语义**
// softmax(T/(√d·2^p))·V（语义对拍——pool.cpp 的 inv_k 语义对拍同口径）。
// 真实预训练权重的标准温度域扩展（softmax Newton z0 重定标至 ±3+ 域 /
// A2B 归一化 z0 路线）是 M4+ 债务（如实登记 PROGRESS）。
//
// ============ scale 链（全链 s = ctx.scale() = 14——softmax-ot 强制契约）====
//   x/Wq/Wk/Wv（scale 14）→ Q/K/V = trunc(matmul raw 28, 14)（scale 14）
//   → T_raw = Q·K^T（raw 28）→ S = trunc(T_raw·c, 28+p)（scale 14）
//   → z = softmax 逐 token（scale 14——softmax_ot 输出与输入同域）
//   → Y_raw = Z·V（raw 28）→ y = trunc(Y_raw, 14)（scale 14）。
//
// ============ 输入形态（tests/transformer_test.cc run_ln_fused 同款）============
//   args[0] = x：kShare（双方各 M·D 元素）；
//   args[1..3] = Wq/Wk/Wv：kShare（D·D 双方份额）或 kLocalPlain（server
//               明文 D·D——client 侧 kLocalPlain 由 matmul 后端显式拒绝）。
// 输出：单元素 vector{y 的本方份额（M·D 元素，行主序，scale 14）}。
//
// ============ 物料账单（实际 acquire 口径，每次 online）============
//   triple_matmul(M, D, D)          × 3  [Q/K/V 投影]
//   triple_matmul(M, D, M)          × 1  [QK^T]
//   triple_matmul(M, M, D)          × 1  [·V]
//   triple(17, M) + trunc(8, M, 14) + trunc(8, M, 26) + trunc(1, M, 38)
//                                    × M  [softmax 每 token（softmax_ot.h 账单）]
//   trunc(1, M·D, 14)               × 4  [Q/K/V/Y 重缩放]
//   trunc(1, M·M, 28)              × 1  [S 预缩放（p 已吸收在 c_p 的量化中）]
//
// 用户视角：
//   SecureAttention attn({M, D, p}, "ot");
//   attn.offline(ctx);
//   auto y = attn.online(ctx, {InputArg(x_share), InputArg(Wq, kLocalPlain),
//                              InputArg(Wk, kLocalPlain), InputArg(Wv, kLocalPlain)});
#ifndef SHAREA_OPS_TRANSFORMER_ATTENTION_H_
#define SHAREA_OPS_TRANSFORMER_ATTENTION_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// AttentionParams：attention 壳的形状/档位参数（bind 时拷贝）。
struct AttentionParams {
  std::uint32_t n_tokens = 0;       // M（token 数；softmax 逐 token 的行数）
  std::uint32_t d_model = 0;        // D（特征维；单头 d_head = d_model）
  // softmax 入域预缩放位数 p（公开参数，默认 0 = 不缩放——头注"入域预缩放
  // 推导"节）。p > 0 时 softmax 温度 ×2^p（语义声明见头注）。
  std::uint32_t prescale_bits = 0;
};

// SecureAttention：单头自注意力编排壳（无自有后端——经注册表组合
// matmul + softmax，见头注组合路线决策）。
//
// 生命周期/线程契约：一个实例属一方的一个调用线程（内部子 kernel 实例
// 随壳归属）；online 可重复调用（每次消耗一份头注物料账单）。
class SecureAttention {
 public:
  SecureAttention(AttentionParams params, const char* backend_name) noexcept;

  ~SecureAttention() = default;
  SecureAttention(const SecureAttention&) = delete;
  SecureAttention& operator=(const SecureAttention&) = delete;
  SecureAttention(SecureAttention&&) noexcept = default;
  SecureAttention& operator=(SecureAttention&&) noexcept = default;

  bool valid() const noexcept { return m_valid; }

  // 离线阶段：4 个子 kernel 的池预检（延迟语义同 matmul-ot：不足不报错，
  // online 首报 shortage）。offline 顺序 = online 消费顺序（FIFO 对账）。
  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 在线阶段：头注 scale 链全段。输入契约见文件头（4 输入）。
  // 返回：单元素 vector{y 份额（M·D 元素，scale 14）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                  std::vector<InputArg> args);

 private:
  AttentionParams m_params;
  bool m_valid = false;
  // 子 kernel 实例（经注册表 lookup 构造；bind 已完成）。
  std::unique_ptr<IBackendKernel> m_mm_proj;  // ("matmul", b) {M, D, D}：Q/K/V 投影
  std::unique_ptr<IBackendKernel> m_mm_qk;    // ("matmul", b) {M, D, M}：Q·K^T
  std::unique_ptr<IBackendKernel> m_sm;       // ("softmax", b) {M}：逐 token
  std::unique_ptr<IBackendKernel> m_mm_y;     // ("matmul", b) {M, M, D}：Z·V
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_TRANSFORMER_ATTENTION_H_
