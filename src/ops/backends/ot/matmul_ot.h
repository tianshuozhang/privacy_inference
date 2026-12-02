// ops/backends/ot/matmul_ot.h —— MatMul-OT 后端（Beaver triple M1 版）
// （development-plan.md §6.1-7、§2.2 线性层 ot 路线（CrypTFlow2）；任务书 M1 简化）
//
// ============ M1 简化声明（如实） ============
// 在线协议 = 标准 Beaver 三元组矩阵乘法（1 轮：e/f 公开交换）；离线 triple
// 物料 = dealer 式生成（share/triple.h 的 make_triple_matmul，由 sim/部署侧
// dealer 生成入两方池——后端只从 MaterialPool acquire）。
// 严格说这是 SS-backend 的 triple 版本；"ot" 后端名的完整语义（CrypTFlow2
// 式经 OT 扩展离线生成 triple）M2 落地：triple 物料源替换为 IKNP-based 生成
// （crypto/ot iknp.h 纯缓冲区 API 之上包装，ops/backends/ot/ 新增
// triple_source.cpp + 注册 LocalMaterialSource generator——接口/在线协议/
// 物料布局三不变）。
//
// ============ 在线协议（Beaver 矩阵版，1 轮） ============
// 输入（壳已校验长度）：x 份额（kShare，双方各 <x>_i，M×K）；W：kShare（双方
// 份额，K×N）或 kLocalPlain（server 明文 K×N——**W 明文绝不上信道**：server
// 视 <W>_server := W、client 视 <W>_client := 0——加法份额语义（W + 0 = W），
// 协议统一按"双方各持 W 份额"执行，明文持有方本地代入、零额外交互）。
// triple 物料（pool，shape = triple_matmul_shape(M,K,N)）：
//   A: M×K、B: K×N、C = A·B: M×N，均持本方份额。
// 步骤：
//   1. e = <x>_i − <A>_i（M×K）；f = <W>_i − <B>_i（K×N）（环运算，本地）；
//   2. 互发 (e_i, f_i)（公开值——Beaver 标准公开交换，(MK + KN) 元素双向）；
//   3. e = e_0 + e_1（= x − A）；f = f_0 + f_1（= W − B）（公开重构）；
//   4. <y>_i = <C>_i + e·<W>_i + <x>_i·f − i·(e·f)
//      （e·f 为矩阵积 M×N；正确性：
//        Σ<y> = C + e·W + x·f − e·f
//             = AB + (x−A)W + x(W−B) − (x−A)(W−B) = x·W ✓）
//      步骤 4 的 e·<W>_i / <x>_i·f：公开矩阵 × 本方份额的本地矩阵积（公开
//      数乘组合，无新交互）。
//
// 定点语义注记：输入 x/W 为定点份额（s 位编码）。x·W 后的 2^s 重缩放（截断）
// **不在本后端**（layer 链上：y 的定点值 = x·W/2^s——后端输出 y 的份额是
// x·W 的原环积，调用链负责截断（share::trunc_share），见 tests/ops_test.cc
// 的 mini 网络层链）。
//
// 注册：SCL_REGISTER_BACKEND("matmul", "ot", ...)（cpp 文件尾）；
// meta：SecurityLevel = kSemiHonest、auth_compat = kPlain。
//
// 依赖：M1 triple 版零 crypto 直依赖（include 只 share/registry/runtime）；
// M2 版（IKNP triple source）才 include crypto/ot。
#ifndef SHAREA_OPS_BACKENDS_OT_MATMUL_OT_H_
#define SHAREA_OPS_BACKENDS_OT_MATMUL_OT_H_

#include <cstddef>
#include <cstdint>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// MatMulOtBackend：("matmul", "ot") 后端（Beaver triple M1 版）。
//
// 生命周期：工厂构造 → bind(&MatMulShape)（壳调用；类型擦除 down cast）→
// offline（池预检）→ online（可多次：每次消耗一份 triple 物料）。
// **线程契约**：一个实例属一方的一个调用线程（两方各持各的实例）。
class MatMulOtBackend final : public IBackendKernel {
 public:
  MatMulOtBackend() noexcept = default;
  ~MatMulOtBackend() override = default;
  MatMulOtBackend(const MatMulOtBackend&) = delete;
  MatMulOtBackend& operator=(const MatMulOtBackend&) = delete;

  // 参数绑定（params -> const MatMulShape*；bind 内拷贝）。
  [[nodiscard]] Status bind(const void* params) override;

  // offline：池预检（stock ≥ 1 即 ok；不预取——acquire 留给 online 保证
  // FIFO 对账简单 + 多次 online 语义清晰）。scale 记录（协议透传）。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // online：Beaver 协议（头注步骤 1-4）。ctx.scale 记录的 s 由调用链截断
  // 消费（本后端无截断——见定点语义注记）。
  // 输入契约：args[0] = x（kShare，M*K）；args[1] = W（kShare 或 server
  // kLocalPlain，K*N——client 侧 kLocalPlain 为协议错误）。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                  std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_m = 0;
  std::uint32_t m_k = 0;
  std::uint32_t m_n = 0;
  unsigned m_scale = 0;  // 定点 s（ctx.scale 记录；本协议无缩放语义，透传）
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_OT_MATMUL_OT_H_
