// ops/backends/gc/relu_gc.h —— ReLU-GC 后端（Millionaires' GC + Beaver triple）
// （development-plan.md §2.2 非线性层 gc 路线、§6.3-5）
//
// ============ 协议（在线 1 轮 w 交换 + GC garble/eval + Beaver 帧） ============
// 目标：d = [x ≥ 0]（x 有符号，补码 x_u ∈ [0, 2^64)；x<0 ⟺ x_u ≥ 2^63）。
//
// 物料（dealer，make_relu_gc_material_pair）：
//   R 均匀随机 ∈ [0, 2^64)；r = [R ≥ 2^63]（wrap 位）；
//   (A,B,C) 逐元素 triple（x·d Beaver 乘法用）；
//   gc 段：garbler（P0）持 R/r 明文，evaluator（P1）持 0。
//
// 在线步骤（双方对称 + GC garbler/evaluator 角色分工）：
//   1. w_i = <x>_i + <R>_i（本地）；互发 w_i → w = x_u + R mod 2^64（公开）。
//      泄漏：w = x_u + R，R 一致随机单次使用——w 是 x_u 的一次一密，公开安全。
//   2. DReLU 指示 d（核心公式，与 relu_fss 同——4 象限证明见 relu_fss.h）：
//        d = [w < α1] − [w < α2] + r
//      α1 = (R+2^63) mod 2^64；α2 = R；全无符号环序比较。
//      **GC 实现**：两个比较（w < α1, w < α2）经 Millionaires' GC：
//        - garbler（P0）持 R 明文 → 构造 α1/α2，garble 比较电路 C(w<α)，
//          传 gc + active labels（α 的 label + 常量）给 evaluator；
//        - evaluator（P1）持 w 公开 + α 的 label（garbler 传），eval 电路
//          得 [w<α1]、[w<α2] 明文 bit（evaluator 得明文比较结果）；
//        - **份额构造**：evaluator 得明文 [w<α1]、[w<α2]——semi-honest 下
//          诚实份额化：d_1 = ([w<α1] − [w<α2] + r) + mask，d_0 = -mask
//          （mask 随机，evaluator 选，传 d_0 给 garbler——但 garbler 不知
//          [w<α]，evaluator 知明文。**简化**：evaluator 直接传 d 的份额
//          给 garbler：d_1 = d + mask, d_0 = -mask，传 d_0）。
//          **更简（本实现）**：evaluator 得 d 明文，构造加法份额：
//          d_0 = mask（传 garbler），d_1 = d - mask（evaluator 持）。
//          garbler 收 d_0 = mask（不知 d）；evaluator 持 d_1 = d - mask。
//          两份之和 = mask + d - mask = d ✓。
//   3. y = x·d（逐元素 Beaver：e = x−A、f = d−B 公开交换）。
//   4. 定点语义：d ∈ {0,1} 指示位（无量纲）——y = x·d 无 2^s 增幅，无需截断
//      （同 relu_fss.h 注记）。
//
// ============ 通信量（gc vs fss 对比，§2.2 如实声明） ============
// fss 后端：DCF key 离线生成（key 段物料），在线 w 交换 + Beaver 交换；
//   在线通信 = 2×n×8B（w 帧）+ 2×n×8B（Beaver e/f 帧）= 4n×8B = 32n 字节。
// gc 后端：在线 w 交换 + GC 电路（garbler→evaluator）+ Beaver 交换；
//   在线通信 = 2×n×8B（w 帧）+ GC 电路（每元素 2 比较电路，每电路 ~7d 门
//   ×4 row×16B ≈ 448d 字节/元素，d=64 → 28672 字节/元素）+ 2×n×8B（Beaver）
//   + d 份额传输（n×8B）。**gc 通信远大于 fss**（fss 在线 O(n)，gc 在线
//   O(n·d·门数)）——§2.2 "gc 通信大"如实声明，正确性优先。
//
// ============ 与 relu_fss 的结构差异 ============
// - DCF key 段 → GC 物料段（R/r 明文，garbler 持）；
// - DCF eval（本地）→ GC garble+eval（在线交互，garbler 传电路给 evaluator）；
// - DReLU 份额构造：fss 双方对称 eval（各自 DCF eval，份额自然分裂）；
//   gc evaluator 得明文，需份额化传 garbler（semi-honest 诚实假设）。
//
// ============ ⚠ 已知局限（如实声明） ============
// 1. 4-row garbled AND（非严格半门单密文）——通信量更大（half_gate.h 头注）。
// 2. 半诚实安全（evaluator 诚实份额化 d——恶意 evaluator 可传错误 d_0）。
// 3. 在线通信量远大于 fss（正确性优先，报告如实对比）。
#ifndef SHAREA_OPS_BACKENDS_GC_RELU_GC_H_
#define SHAREA_OPS_BACKENDS_GC_RELU_GC_H_

#include <cstddef>
#include <cstdint>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// ReluGcBackend：("relu", "gc") 后端（Millionaires' GC + Beaver 组合）。
class ReluGcBackend final : public IBackendKernel {
 public:
  ReluGcBackend() noexcept = default;
  ~ReluGcBackend() override = default;
  ReluGcBackend(const ReluGcBackend&) = delete;
  ReluGcBackend& operator=(const ReluGcBackend&) = delete;

  // params -> const std::uint32_t*（元素数 n；bind 内拷贝）。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（同 matmul-ot 的延迟语义）。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：头注协议（w 帧 + GC garble/eval + d 份额化 + Beaver 帧）。
  // 输入契约：args[0] = x（kShare，n 元素）。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                  std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_n = 0;
  unsigned m_scale = 0;
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_GC_RELU_GC_H_
