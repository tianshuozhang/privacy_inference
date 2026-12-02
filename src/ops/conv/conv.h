// ops/conv/conv.h —— SecureConv 用户 API 壳（development-plan.md §2.2
// "Conv 统一 im2col → MatMul（正确性优先）"、§6.3-4；coding-standard.md §4.7）
//
// 职责宪章（§5.2）：同 matmul 壳（shape 校验、输入分发、后端调用；零 crypto）。
//
// ============ conv→matmul 组合的横向依赖决策（PROGRESS 决策日志项）============
// §5.1-5 禁横向依赖（ops/matmul 不 include ops/relu；组合发生在 api/ 或用户代码）
// 与 §2.2 "Conv 统一 im2col → MatMul" 存在文档内部张力。决策（任务书 M2-6.3-4
// 第 6 项，方案 a 落地）：**conv 壳经注册表 lookup("matmul", backend) 动态取
// matmul kernel（运行时 lookup，无编译期横向 include）**——ops/conv 不 include
// ops/matmul/matmul.h，§5.1-5 编译期禁令不触碰；§2.2 的协议级复用（Beaver
// 在线协议 = matmul 后端的协议）完整保留。类型擦除载荷（MatMulShape）经
// registry 契约传递，不引用 sharea::ops::MatMulShape 类型名。
//
// ============ 算子语义 ============
// 输入 x：[C, H, W]（kShare，双方各持份额；行主序展平 C·H·W）；
// 权重 W：[out_c, C, k_h, k_w]（kLocalPlain——server 持明文，绝不上信道；
//   或 kShare 双方份额）；行主序展平 out_c·C·k_h·k_w；
// 输出 y：[out_c, out_h, out_w]（kShare，双方各持份额）。
//
// out_h = (H + 2·pad_h − k_h)/stride_h + 1（向下取整，同 Caffe/PyTorch valid
// 语义——非整除时丢弃尾部不满窗口，与明文 oracle 对拍口径一致）；
// out_w 同理。
//
// ============ 定点/截断语义（与既有链一致）============
// im2col/权重重排是公开线性变换（零通信），share 域本地重排秘密性保持；
// conv 输出定点域 (s+s)→s 截断**由调用链负责**（matmul_ot 后端无截断——
// 输出 = im2col 矩阵的原环积含 2^s 增幅，见 ops/backends/ot/matmul_ot.h 定点
// 语义注记；调用方接 share::trunc_share，与 examples/mnist_lenet fc 层同模式）。
// bias：输入形态可选并入（args[2]，kLocalPlain/kPublicConst 公开值）——
// 与 mnist_lenet 的"P0 加 bias、P1 加 0"加法份额化模式等价：公开常量由
// P0 并入份额（无交互）。
//
// 用户视角：
//   SecureConv conv(ConvParams{...}, "ot");
//   conv.offline(ctx);
//   auto y = conv.online(ctx, {InputArg(x_share), InputArg(W, kLocalPlain)});
//   // y 需调用方接 trunc_share（见上）——与 fc 层链同构。
#ifndef SHAREA_OPS_CONV_CONV_H_
#define SHAREA_OPS_CONV_CONV_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// ConvParams：SecureConv 的形状/步长/填充参数（公开协议参数）。
// M2 支持任意 stride/pad（参数化；pad=0 与 same 型配置均由参数表达）。
struct ConvParams {
  std::uint32_t in_c = 0;   // 输入通道 C
  std::uint32_t in_h = 0;   // 输入高 H
  std::uint32_t in_w = 0;   // 输入宽 W
  std::uint32_t out_c = 0;  // 输出通道（卷积核数）
  std::uint32_t k_h = 0;    // 核高
  std::uint32_t k_w = 0;    // 核宽
  std::uint32_t stride_h = 1;
  std::uint32_t stride_w = 1;
  std::uint32_t pad_h = 0;  // 双侧对称填充（上下/左右各 pad）
  std::uint32_t pad_w = 0;
};

// im2col 参数（registry 类型擦除传递给 matmul 后端的载荷；**不引用
// sharea::ops::MatMulShape**——横向依赖决策：conv 不 include ops/matmul）。
// 布局契约与 MatMulShape 二进制一致（三个 uint32 的 M/K/N——registry bind
// 的类型擦除通道按字节透传，matmul 后端 down cast 的布局契约由本结构定义侧
// 注记保证；static_assert 于 conv.cpp）。
struct Im2ColParams {
  std::uint32_t M = 0;  // = out_c
  std::uint32_t K = 0;  // = in_c·k_h·k_w
  std::uint32_t N = 0;  // = out_h·out_w
};

// SecureConv：im2col 卷积算子壳（构造/生命周期语义同 SecureMatMul）。
class SecureConv {
 public:
  // backend_name：底层的 matmul 后端名（"ot"/"he"……——经注册表
  // lookup("matmul", backend) 动态取得，见头注横向依赖决策）。
  SecureConv(ConvParams params, const char* backend_name) noexcept;

  ~SecureConv() = default;
  SecureConv(const SecureConv&) = delete;
  SecureConv& operator=(const SecureConv&) = delete;
  SecureConv(SecureConv&&) noexcept = default;
  SecureConv& operator=(SecureConv&&) noexcept = default;

  // 元数据透传（底层 matmul 后端的 SecurityLevel 等；未绑定返回 nullptr）。
  const BackendMeta* meta() const noexcept { return m_meta; }

  // 派生输出形状（公开值；构造失败（未绑定）返回 0）。
  std::uint32_t out_h() const noexcept { return m_params_valid ? m_out_h : 0; }
  std::uint32_t out_w() const noexcept { return m_params_valid ? m_out_w : 0; }
  std::uint32_t out_elems() const noexcept {
    return m_params_valid ? m_out_h * m_out_w : 0;
  }

  // 离线阶段：驱动底层 matmul kernel 的 offline（物料池预检语义同
  // SecureMatMul）。
  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 在线阶段：im2col（本方份额本地重排，零通信）→ Beaver matmul（1 轮）。
  // 输入：
  //   args[0] = x：kShare（C·H·W 元素，本方份额）；
  //   args[1] = W：kLocalPlain（server 明文 out_c·C·k_h·k_w——壳内份额化
  //              <W>_server = W / client = 0，明文绝不上信道；**client 侧
  //              kLocalPlain = 编排错误，online 显式拒绝**）或
  //              kShare（双方份额）；
  //   （matmul 后端对接：y = W·im2col(x)——W 重排后占 matmul 的 x 位
  //    [M=out_c, K=kk]、col 占 matmul 的 W 位 [K=kk, N=ohw]（matmul 契约
  //    y[M,N] = x[M,K]·W[K,N]，W 在右操作数位——见 conv.cpp 步骤 3 注记）。
  //   args[2] = bias（可选，kLocalPlain/kPublicConst，out_c 元素公开值；
  //              P0 并入输出份额、P1 不动——公开常量份额化，零交互）。
  // 返回：单元素 vector{y 份额（out_c·out_h·out_w，行主序 [oc][oh][ow]）}。
  // 定点：y 为 (s+s) 域（matmul 原环积）——调用方负责 trunc_share。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                  std::vector<InputArg> args);

 private:
  ConvParams m_params;
  std::uint32_t m_out_h = 0;
  std::uint32_t m_out_w = 0;
  bool m_params_valid = false;
  const BackendMeta* m_meta = nullptr;  // registry 单例（进程生命周期）
  std::unique_ptr<IBackendKernel> m_kernel;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_CONV_CONV_H_
