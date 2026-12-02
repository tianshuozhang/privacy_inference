// ops/poly/poly.h —— SecurePolyMul2 用户 API 壳（development-plan.md §6.4-2、
// §5.5 用户视角；coding-standard.md §4.7 offline/online 对称）
//
// 职责宪章（§5.2）：同 matmul/relu 壳（shape 校验、输入分发、后端调用——
// **不实现密码原语本体**；本壳不 include crypto 任何头（check-deps 规则 1
// 家族：壳只 include registry/share/runtime/ops(verify_session)））。
//
// 用户视角（主文档 §5.5 冻结语义的 M3-6.4-2 落地）：
//   SecurePolyMul2 mul2(n, "poly");
//   mul2.offline(ctx);                                   // 离线：物料预备
//   auto z = mul2.online(ctx, {InputArg(x_share),         // x：份额（n 元素）
//                              InputArg(y_share),         // y：份额（n 元素）
//                              InputArg(w_share)});       // w：份额（n 元素）
//
// 输入契约（poly 后端）：args[0]/args[1]/args[2] = x/y/w（均 kShare，各 n
// 元素）。输出：z = x·y·w 的本方份额（n 元素；原环积——定点语义/截断归
// 调用链，见 poly2.h 头注定点语义注记）。
//
// 协议委托：全部计算/通信经注册表 lookup 的 IBackendKernel（机制一）。
// 壳不持有协议状态（online 可重复调用：每次消耗一份离线物料）。
#ifndef SHAREA_OPS_POLY_POLY_H_
#define SHAREA_OPS_POLY_POLY_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// SecurePolyMul2：双输入乘-乘链算子（z = x·y·w，逐元素）的用户 API 壳。
//
// 构造：元素数 n + 后端名（注册表 lookup；M3 落地 ("mul2", "poly")——乘法
// 三元组链后端）。绑定失败不抛（未绑定态）；offline()/online() 首报错误
// （延迟报错：构造处无 Result 通道——与 SecureMatMul/SecureReLU 同语义）。
class SecurePolyMul2 {
 public:
  // n：元素数（一维向量语义）；backend_name：后端名（"poly"）。
  SecurePolyMul2(std::uint32_t n, const char* backend_name) noexcept;

  ~SecurePolyMul2() = default;
  SecurePolyMul2(const SecurePolyMul2&) = delete;
  SecurePolyMul2& operator=(const SecurePolyMul2&) = delete;
  SecurePolyMul2(SecurePolyMul2&&) noexcept = default;
  SecurePolyMul2& operator=(SecurePolyMul2&&) noexcept = default;

  // 元数据透传（SecurityLevel 等；未绑定返回 nullptr）。
  const BackendMeta* meta() const noexcept { return m_meta; }

  // 离线阶段：驱动 backend->offline（池预检——延迟语义见后端）。
  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 在线阶段：三元组链协议经后端执行（单轮三值合并交换）。
  // 输入：args[0]/[1]/[2] = x/y/w（均 kShare，各 n 元素）。
  // 返回：单元素 vector{z = x·y·w 的本方份额（n 元素）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                  std::vector<InputArg> args);

 private:
  std::uint32_t m_n = 0;
  const BackendMeta* m_meta = nullptr;  // 注册表指针（进程生命周期：registry 单例）
  std::unique_ptr<IBackendKernel> m_kernel;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_POLY_POLY_H_
