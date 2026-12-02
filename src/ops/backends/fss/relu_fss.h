// ops/backends/fss/relu_fss.h —— ReLU-FSS 后端（DCF + Beaver triple 组合，Pika 路线）
// （development-plan.md §2.2 非线性层 fss 路线、§6.1-7）
//
// ============ ⚠ 已知隐私局限（继承 DCF M1 债务，如实声明） ============
// DCF（crypto/fss/dcf.h 头注"M1 债务"）：Δ 公开时持钥方可逐层恢复 α_i。本后端
// 的 Δ = 1 公开 → **本后端为功能正确性版本，不得用于生产隐私场景**；
// M2 DCF 标准构造重写（Eval 接口不变，本后端无感）。登记于 PROGRESS.md 债务项。
//
// ============ 协议（在线 1 轮 w 交换 + Beaver 帧；输出 y = x·[x≥0] 份额） ============
// 目标：d = [x ≥ 0]（x 有符号解释，补码 x_u ∈ [0, 2^64)；x<0 ⟺ x_u ≥ 2^63）。
// 份额视角下 MSB(x) 不可本地读（加法份额的 MSB ≠ MSB 的份额）——经掩码比较。
//
// 物料（dealer，share/triple.h 的 make_relu_material_pair，池化经 MaterialPool）：
//   R 均匀随机 ∈ [0, 2^64)；r = [R ≥ 2^63]（wrap 位）；key1 = DCF(α1 = R+2^63,
//   Δ=1)；key2 = DCF(α2 = R, Δ=1)；triple (A,B,C)（x·d 的 Beaver 乘法用）。
//
// 在线步骤（双方对称执行）：
//   1. w_i = <x>_i + <R>_i（本地）；互发 w_i → w = x_u + R mod 2^64（公开）。
//      泄漏分析：w = x_u + R，R 一致随机且单次使用（每份物料只消费一次）——
//      w 是 x_u 的一次一密，公开 w 不泄 x_u。
//   2. 本地 eval：e1_i = dcf_eval(key1_i, w)；e2_i = dcf_eval(key2_i, w)。
//      DCF 性质（dcf.h）：eval(0,k0,x) − eval(1,k1,x) ≡ Δ·[x < α] (mod 2^64)。
//   3. DReLU 指示份额（核心公式 + 完整证明）：
//        d = [w < α1] − [w < α2] + r
//      4 象限证明（α1 = (R+2^63) mod 2^64；α2 = R；全无符号环序比较）：
//      (1) x≥0, R<2^63：α1 = R+2^63 ∈ [2^63,2^64)；w = R+x_u，x_u<2^63
//          ⇒ w ∈ [R, R+2^63) ⊂ [0, 2^64) 无环绕：[w<α1]=1（w<R+2^63 恒真）；
//          [w<α2]=[w<R]=0（w≥R）；r=0 → d = 1−0+0 = 1 ✓
//      (2) x<0, R<2^63：x_u ∈ [2^63,2^64) ⇒ w = R+x_u−2^64 ∈ [R−2^63, R)
//          ⊂ [0, 2^63)：[w<α1]=1（w<2^63≤α1）；[w<α2]=[w<R]=1；r=0
//          → d = 1−1+0 = 0 ✓
//      (3) x≥0, R≥2^63：α1 = R−2^63 ∈ [0,2^63)；w = R+x_u（x_u<2^63）：
//          - 不环绕段（x_u < 2^64−R）：w ∈ [R, 2^64)：[w<α1]=[w<R−2^63]=0
//            （w≥R>R−2^63）；[w<α2]=[w<R]=0；r=1 → d = 0−0+1 = 1 ✓
//          - 环绕段（x_u ≥ 2^64−R）：w = R+x_u−2^64 ∈ [0, 2^63)：
//            [w<α1]=[w<R−2^63]：w = x_u−(2^64−R) < R−2^63 ⟺ x_u < 2^63
//            （恒真）→ 1；[w<α2]=[w<R]=1（w<2^63≤R）；r=1 → d = 1−1+1 = 1 ✓
//      (4) x<0, R≥2^63：x_u ∈ [2^63,2^64) ⇒ R+x_u ≥ 2^64 恒环绕：
//          w = R+x_u−2^64 ∈ [R−2^63, R)：[w<α1]=[w<R−2^63]=0（w≥R−2^63）；
//          [w<α2]=[w<R]=1；r=1 → d = 0−1+1 = 0 ✓
//      份额构造（Δ=1 的 DCF 差即 {0,1} 指示的份额对）：
//        [w<α] 份额对 = (eval(k_0, w), −eval(k_1, w))——两份之和 ≡ [w<α]。
//        <d>_0 = e1_0 − e2_0 + <r>_0
//        <d>_1 = −e1_1 + e2_1 + <r>_1
//        （和 = [w<α1] − [w<α2] + r = d ∈ {0,1} ✓）
//   4. y = x·d（逐元素 Beaver：x、d 均份额——e = x−A、f = d−B 公开交换，
//      <y>_i = <C>_i + e·<d>_i + f·<x>_i − i·e·f；Beaver 正确性同 matmul-ot
//      头注；帧序：w 帧先、Beaver 的 e/f 帧后，同一次 online 内固定顺序）。
//   5. 定点语义：d ∈ {0,1} 指示位（无量纲）——y = x·d 无 2^s 增幅，
//      **无需截断**（任务书设想的 (s+s)→s 前提不成立：d 是指示位非定点值，
//      与 x 的乘积保持 x 的定点域——修正说明入报告）。
//      "在线 1 轮"口径：一次 online 阶段（w 交换 + Beaver 交换两个方向帧，
//      严格 RTT 轮数 = 2——报告如实说明）。
//
// ============ 与任务书的偏差记录（报告声明） ============
// 1. DCF key 物料经 MaterialPool 池化（与 triple 同一"dealer 生成、按份消耗"
//    分类；非"offline 直调 dcf_gen"）：DCF key 与 R/r/α 的一致性关联要求
//    "整份关联物料一次 acquire"——正确性必需（分开池化会跨物料错配）。
//    分类决策见 share/triple.h 头注。
// 2. 严格 RTT 轮数 = 2（w 帧 + Beaver 帧）；"1 轮"按 online 阶段口径。
// 3. 无截断（d 是指示位）。
#ifndef SHAREA_OPS_BACKENDS_FSS_RELU_FSS_H_
#define SHAREA_OPS_BACKENDS_FSS_RELU_FSS_H_

#include <cstddef>
#include <cstdint>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// ReluFssBackend：("relu", "fss") 后端（DCF + Beaver 组合，协议见上）。
class ReluFssBackend final : public IBackendKernel {
 public:
  ReluFssBackend() noexcept = default;
  ~ReluFssBackend() override = default;
  ReluFssBackend(const ReluFssBackend&) = delete;
  ReluFssBackend& operator=(const ReluFssBackend&) = delete;

  // params -> const std::uint32_t*（元素数 n；bind 内拷贝）。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（同 matmul-ot 的延迟语义）。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：头注协议（w 帧 + Beaver 帧）。
  // 输入契约：args[0] = x（kShare，n 元素）。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                  std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_n = 0;
  unsigned m_scale = 0;
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_FSS_RELU_FSS_H_
