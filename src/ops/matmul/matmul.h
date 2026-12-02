// ops/matmul/matmul.h —— SecureMatMul 用户 API 壳（development-plan.md §5.5 用户视角、
// §6.1-7；coding-standard.md §4.7 offline/online 对称）
//
// 职责宪章（§5.2）：ops 壳做 shape 校验、输入分发、后端调用——**不实现密码
// 原语本体**（协议在 ops/backends/<proto>/）；本壳不 include crypto 任何头
// （check-deps 规则 1 家族：壳只 include registry/share/runtime——ops 的 crypto
// 接触只经 backends/<proto>/）。
//
// 用户视角（主文档 §5.5 冻结语义）：
//   SecureMatMul mm({M, K, N}, "ot");
//   mm.offline(ctx);                                        // 离线：物料预备
//   auto y = mm.online(ctx, {InputArg(x_share),             // x：份额
//                            InputArg(W, kLocalPlain)});    // W：server 明文
//
// M1 语义注记（与主文档 §5.5 的对齐，报告如实声明）：
// - offline/online 收 PartyCtx&（party+pool+scale 聚合，runtime/party_ctx.h）；
// - online 输入为 std::vector<InputArg>（InputArg 不可拷贝——Share move-only；
//   调用方原地构造 vector，§5.5 的 {…} 初始化列表语义等价落地）；
// - 返回 Result<std::vector<Share>>（单输出 M*N 元素；Result 全库统一 §5.5）。
//
// 输入契约（M1 ot 后端）：
//   args[0] = x：kShare（双方各传本方 x 份额，M*K 元素）；
//   args[1] = W：kLocalPlain（server 侧传明文 K*N，client 侧传占位——
//              W 明文仅 server 使用、绝不上信道）或 kShare（双方份额）。
//
// 协议委托：全部计算/通信经注册表 lookup 的 IBackendKernel（机制一）。
// 壳不持有协议状态（online 可重复调用：每次消耗一份离线物料）。
#ifndef SHAREA_OPS_MATMUL_MATMUL_H_
#define SHAREA_OPS_MATMUL_MATMUL_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// MatMulShape：{M, K, N}（y[M,N] = x[M,K] · W[K,N]，行主序展平）。
struct MatMulShape {
  std::uint32_t M = 0;
  std::uint32_t K = 0;
  std::uint32_t N = 0;

  std::size_t x_elems() const noexcept { return static_cast<std::size_t>(M) * K; }
  std::size_t w_elems() const noexcept { return static_cast<std::size_t>(K) * N; }
  std::size_t y_elems() const noexcept { return static_cast<std::size_t>(M) * N; }
};

// SecureMatMul：矩阵乘算子的用户 API 壳。
//
// 构造：shape + 后端名（注册表 lookup：后端不存在 -> 未绑定态，
// offline/online 返回 kUnsupported——构造不 abort：后端名来自用户输入，
// 可预期错误）。构造点同步 SecurityLevel 元数据（meta()）。
class SecureMatMul {
 public:
  // 构造：绑定 (shape, backend_name)。绑定 kernel 经工厂构造 + bind(shape)。
  // 失败不抛（未绑定态）；offline() 首报错误（延迟报错：构造处无 Result 通道）。
  SecureMatMul(MatMulShape shape, const char* backend_name) noexcept;

  ~SecureMatMul() = default;
  SecureMatMul(const SecureMatMul&) = delete;
  SecureMatMul& operator=(const SecureMatMul&) = delete;
  SecureMatMul(SecureMatMul&&) noexcept = default;
  SecureMatMul& operator=(SecureMatMul&&) noexcept = default;

  // 元数据透传（SecurityLevel 等；未绑定返回 nullptr）。
  const BackendMeta* meta() const noexcept { return m_meta; }

  // 离线阶段：驱动 backend->offline（M1 ot：物料池预检——dealer 生成的
  // triple 已由 sim/部署侧入池；池空不报错（首次 online 报 shortage），
  // 成功条件 = 注册表绑定有效）。
  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 在线阶段：Beaver 协议经后端执行（一轮 e/f 公开交换）。
  // 返回：单元素 vector{y 的本方份额（M*N）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                  std::vector<InputArg> args);

 private:
  MatMulShape m_shape;
  const BackendMeta* m_meta = nullptr;  // 注册表指针（进程生命周期：registry 单例）
  std::unique_ptr<IBackendKernel> m_kernel;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_MATMUL_MATMUL_H_
