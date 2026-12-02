// ops/backends/poly/poly2.h —— 乘法三元组链后端（"mul2", "poly"）
// （development-plan.md §2.2 非线性层 poly 路线（SecFormer）、§6.4-2；
// coding-standard.md §4.2/4.4/4.6、§5.1）
//
// ============ 三元组链代数推导（完整证明） ============
// 目标：深度-2 乘法链 z = x·y·w（逐元素，三方输入均为秘密份额）的加法份额，
// 在线单轮公开交换完成（朴素两轮 Beaver → 一轮）。
//
// 记号：<v>_i 为方 i（i ∈ {0,1}）的加法份额（Σ_i <v>_i ≡ v，mod 2^64）；
//       e/f 记公开重构值；方 i 的物料段份额记 <A1>_i 等。
//
// 朴素路线（2 轮）：Beaver1 交换 (e1, f1) 得 <t>（t = x·y，标准三元组
// (A1, B1, C1 = A1·B1)）；t 公开化需第二轮交换；Beaver2 交换 (e2, f2) 得 <z>。
// t 的公开化是第二轮的根源——链式消解把它上移到三元组生成侧。
//
// 物料（"ops.poly.chain2"，7 段关联随机量的份额，poly2_material_shape）：
//   data = [<A1>; <B1>; <C1>; <B2>; <D>; <E>; <C2'>]（各 n 元素连排，7n words）
//   生成侧约束（dealer 明文域可算，material_gen.cpp）：
//     C1 = A1·B1                       —— 第一份 Beaver 三元组
//     B2                               —— w 的掩码（独立一致随机）
//     D  = B1·B2；E = A1·B2            —— 二阶交叉项
//     C2'= C1·B2 = A1·B1·B2            —— 三阶关联项（"C2' = C1·B2" 约束）
//   即 {A1, B1, B2} 的全部 7 个非空单项式的份额（"单项式基"——下方展开恰好
//   逐项覆盖；7 段是单轮协议的必要物料，见"偏差记录"）。
//
// 在线协议（单轮：双方对称"先 send 后 recv"，一轮一帧三值合并交换）：
//   1. e1_i = <x>_i − <A1>_i；f1_i = <y>_i − <B1>_i；e2_i = <w>_i − <B2>_i
//      （本地环运算；消息只依赖本方输入与物料——无接收依赖，可合并单帧）；
//   2. 互发一帧 [e1_i(n); f1_i(n); e2_i(n)]（3n 元素双向）→ 公开重构
//      e1 = x − A1、f1 = y − B1、e2 = w − B2；
//   3. 本地合成（逐元素；头注证明的公式）：
//      <z>_i = <C2'>_i + e2·<C1>_i + (e1·e2)·<B1>_i + (f1·e2)·<A1>_i
//            + (e1·f1)·<B2>_i + e1·<D>_i + f1·<E>_i + [i=0]·(e1·f1·e2)
//
// 正确性证明（逐步推导验证）：
//   由步骤 1/2：x = e1 + A1、y = f1 + B1、w = e2 + B2（重排），故
//     z = x·y·w = (e1+A1)·(f1+B1)·(e2+B2)
//   完全展开（8 项）并逐项归位到本地可算形式：
//     (1) e1·f1·e2                纯公开项（[i=0] 系数归 P0：两方和恰一次）
//     (2) e1·f1·B2                公开×<B2>：本地 (e1f1)·<B2>_i
//     (3) e1·B1·e2                公开×<B1>：本地 (e1e2)·<B1>_i
//     (4) e1·B1·B2 = e1·(B1·B2)   公开×<D>：本地 e1·<D>_i（D = B1B2 物料段）
//     (5) A1·f1·e2                公开×<A1>：本地 (f1e2)·<A1>_i
//     (6) A1·f1·B2 = f1·(A1·B2)   公开×<E>：本地 f1·<E>_i（E = A1B2 物料段）
//     (7) A1·B1·e2 = e2·(A1·B1)   公开×<C1>：本地 e2·<C1>_i（C1 = A1B1）
//     (8) A1·B1·B2 = C2'          物料份额 <C2'>（三阶关联项）
//   两方份额求和（Σ_i，模 2^64；"公开系数 × 份额"两方之和 = 公开系数 × 秘密；
//     [i=0] 公开项两方之和 = 该公开项本身）：
//     Σ_i <z>_i = C2' + e2·C1 + e1e2·B1 + f1e2·A1 + e1f1·B2 + e1·D + f1·E
//                 + e1·f1·e2
//   代回约束（C1 = A1B1、D = B1B2、E = A1B2、C2' = A1B1B2）：
//     = A1B1B2 + e2·A1B1 + e1e2·B1 + f1e2·A1 + e1f1·B2 + e1·B1B2 + f1·A1B2
//       + e1f1e2
//     = (e1+A1)(f1+B1)(e2+B2) 的完全展开（8 项一一对应）= x·y·w ∎
//
// 安全性（semi-honest，与标准 Beaver 同轮廓的论证）：
//   在线消息 (e1_i, f1_i, e2_i) 为本方输入份额与物料份额之差；重构后
//   (e1, f1, e2) = (x−A1, y−B1, w−B2)。(A1, B1, B2) 联合一致随机且与
//   (x, y, w) 独立（C1/D/E/C2' 均为其确定函数，不引入新随机性）——对任意
//   (x,y,w)，(e1,f1,e2) 仍为联合均匀（平移一次一密）：公开不泄露秘密。
//   物料份额（含关联段）不出协议消息（仅本地消费）；每份物料单次消费
//   （acquire 即消耗），掩码不复用——与标准 Beaver 的泄漏轮廓一致。
//
// ============ 轮数口径（如实声明） ============
// 在线 = 1 轮（单帧合并交换 e1/f1/e2；朴素两轮 → 一轮）。主文档 §2.2 poly 行
// "0 轮（三元组）"按非线性层多项式近似的"链合并收益"口径理解（乘-乘链不再
// 产生额外轮）；本 kernel 如实按"在线 1 轮"声明。
//
// ============ 与任务书草图的偏差记录（P1 正确性优先） ============
// 任务书草图物料 = 6 段 [A1,B1,C1,A2,B2,C2']：展开式中 (4) e1·B1·B2 与
// (6) A1·f1·B2 两项含两个独立份额秘密的乘积（B1·B2、A1·B2）——6 段物料内
// 无其份额则在线不可本地合成（份额自由相乘 = 免交互秘密乘法，信息论不可能）。
// 修正：物料扩为 7 段单项式基（补 D = B1·B2、E = A1·B2 两段；草图的 A2 段
// 不参与协议、不设）——在线仍单轮，代数完整可证（上方证明）。
//
// 定点语义注记：输出 z = x·y·w 的原环积份额（本后端无截断——定点链上
// 3s 位小数增幅由调用链截断处理，与 matmul-ot 的链上语义一致，见
// tests/ops_test.cc 的层链模式）。
//
// 注册：SCL_REGISTER_BACKEND("mul2", "poly", ...)（cpp 文件尾）；
// meta：SecurityLevel = kSemiHonest、auth_compat = kPlain。
//
// 依赖：零 crypto 直依赖（include 只 share/registry/runtime/utils/
// ops/verify_session.h——dealer 关联 triple 版，同 matmul-ot 的 M1 triple 姿态）。
#ifndef SHAREA_OPS_BACKENDS_POLY_POLY2_H_
#define SHAREA_OPS_BACKENDS_POLY_POLY2_H_

#include <cstddef>
#include <cstdint>

#include "registry/backend.h"
#include "registry/material.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

#include "ops/verify_session.h"  // VerifySession（M3 直通；M4 恶意校验注入点）

namespace sharea::ops::backends {

// ---- poly2 物料契约（"ops.poly.chain2"）----
// 消费方 = 本后端（poly2.cpp）；生成方 = material_gen.{h,cpp}（dealer 式
// 两半，Prg 一致随机）；池化键 = (poly2_material_type(), poly2_material_shape(n))。
// 布局（7 段连排，各 n 元素）：
//   [<A1>(n); <B1>(n); <C1>(n); <B2>(n); <D>(n); <E>(n); <C2'>(n)]
// 语义约束：C1 = A1·B1；D = B1·B2；E = A1·B2；C2' = C1·B2 = A1·B1·B2
// （完整推导见文件头注证明）。

// 物料类型注册名（池化物料；type id 幂等注册，.cpp 定义）。
inline constexpr const char* kPoly2MaterialName = "ops.poly.chain2";

// poly2 物料类型 id（幂等注册——重复调用返回同一 id）。
MaterialTypeId poly2_material_type();

// poly2 物料 shape（ndim=1，7n words：7 段单项式基连排）。
inline Shape poly2_material_shape(std::size_t n) noexcept {
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(7 * n);
  sh.ndim = 1;
  return sh;
}

// Poly2Backend：("mul2", "poly") 后端（乘法三元组链，协议见文件头注）。
//
// 生命周期：工厂构造 → bind(&params)（壳调用；params = 单 uint32_t 元素数——
// 与 relu 同构，见 ops/poly/poly.cpp 的 PolyMul2Params）→ offline（池预检）→
// online（可多次：每次消耗一份 poly2 物料）。
// **线程契约**：一个实例属一方的一个调用线程（两方各持各的实例；测试侧
// 单实例双线程共用是既有 sim 模式——online 无逐调用可变状态，de facto 安全）。
class Poly2Backend final : public IBackendKernel {
 public:
  Poly2Backend() noexcept = default;
  ~Poly2Backend() override = default;
  Poly2Backend(const Poly2Backend&) = delete;
  Poly2Backend& operator=(const Poly2Backend&) = delete;

  // 参数绑定（params -> const std::uint32_t*（元素数 n）；bind 内拷贝）。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（stock ≥ 1 即 ok；不足延迟到 online 首报
  // kMaterialShortage——与 matmul-ot/relu-fss 同语义）。scale 记录（透传）。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：头注协议（单帧三值合并交换 + 本地合成）。
  // 输入契约：args[0] = x、args[1] = y、args[2] = w（均 kShare，各 n 元素）。
  // 返回：单元素 vector{z = x·y·w 的本方份额（n 元素）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                 std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_n = 0;
  unsigned m_scale = 0;          // 定点 s（ctx.scale 记录；本协议无缩放语义，透传）
  sharea::ops::VerifySession m_verify;  // M4 恶意校验注入点（M3 直通——ops/verify_session.h）
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_POLY_POLY2_H_
