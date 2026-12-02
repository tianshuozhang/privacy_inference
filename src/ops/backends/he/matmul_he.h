// ops/backends/he/matmul_he.h —— MatMul-HE 后端（BFV 密文×明文，M2 版）
// （development-plan.md §6.3-3、§2.2 线性层 he 路线（Cheetah/BumbleBee））
//
// ============ 在线协议（Cheetah 通信方向，M 轮一对一） ============
// 角色（§2.1 主轴）：client 持 x、server 持 W。
// 输入（壳已校验长度）：
//   args[0] = x：kShare（双方各持 <x>_i，M×K）——与 matmul_ot 的输入形态
//   语义对齐（两后端同壳同消费契约：LocalPlain W 时 client 侧 x 份额
//   为 0 份额即可，见下）；
//   args[1] = W：kShare（K×N）或 kLocalPlain（server 明文 K×N——
//   **W 明文绝不上信道**，matmul_ot 同语义：份额化视角 <W>_server := W、
//   <W>_client := 0）。
//
// 协议（每 x 行一轮；线上密文传输，M2 参考实现——通信量如实入基准）：
//   1. [client→server] client 对 x **本方份额** <x>_c 的每一行加密
//      （M 个密文；有界值域：本后端把 x 份额视作**有界定点值**——
//      值域契约见下"值域契约"节）；
//   2. [server] 对每行密文执行密文×明文乘（W 列距打包，crypto/he
//      he_bfv.h 定稿方案）+ 峰处同态掩码 Enc_pk(m_j)；
//      server 的 y 份额 = <x>_s·W − m_j（本地明文积（<x>_s 份额 × W）
//      − 掩码，mod 2^64）；
//   3. [server→client] 单结果密文/行；client 解密峰系数并本地消除掩码
//      （Prg 同流再生 m_j，头注 seed 节）得 Σ_k <x>_c[k]·W[k][j]
//      （无回绕域内精确整数）——y 的 client 份额。
//   正确性：Σ份额 = <x>_c·W + <x>_s·W − m_j + (p_j − m_j 消除后的 Σ)
//   = x·W（mod 2^64）✓（client 份额 = p_j − m_j 直接等于 <x>_c·W 的
//   行内积——份额和 = x·W 精确）。
//
// ============ W kShare 语义（与 matmul_ot 对齐，审计修复） ============
// W 以 kShare 传入时（双方各持 W 份额 <W>_i），server 的本地积
// = <x>_s·<W>_s（**份额×份额**，非 <x>_s·W 全量——加法份额代数：
// server 只能用自己持有的份额对），client 密文乘积 = <x>_c·<W>_c。
// 份额和 = <x>_c·<W>_c + <x>_s·<W>_s（两对角项）——这**不等于**
// x·W（缺交叉项）。故 M2 参考实现**收紧 W 输入契约：仅 kLocalPlain**
// （server 明文 W；kShare W 返回 kUnsupported——审计修复：原实现
// server 拿 <W>_s 当全量 W 用是正确性 bug）。BEAV 三元组式的密文×
// 密文乘 + 重线性化是 M3 路线（Cheetah LUT/matmul 需 pk 侧密文乘）。
// 与 matmul_ot（kShare/kLocalPlain 两形态）的兼容性差异如实声明。
//
// offline：HE 密钥协商（client keygen → 公钥 → server）。协议参数
// （poly/t/值域）由 K 与值域推导（crypto/he choose_params）——
// **val_bits 契约**：本后端值域 = 定点 headroom 域的一半（|值| < 2^30，
// val_bits=30：Tp = ceil(log2K)+62 超探针上限 → **修正**：30 位值域 +
// K=64 已超 56 位上限——值域契约收紧为 val_bits=20（|x 份额元素|、|W|
// < 2^20——定点 s=14 下即 |实数| < 2^6=64 的层输入域，MNIST/CIFAR 激活
// 域内），Tp = ceil(log2K)+42：K=64 → 48、K=1024 → 52、K=4096 → 54——
// 全域 ≤ 56 探针上限内 ✓。**值域是本后端的协议参数（P2：显式契约）**，
// 超域输入 offline/online 拒绝（kInvalidArgument）；更宽值域 M3 旋转
// 打包时重估）。
//
// ============ 掩码种子（线上传输省略，审计优化） ============
// 掩码 m_j 的 Prg 种子 16 字节在 offline 由 **client 生成**（Prg——
// 本后端自己的种子 Prg，非调用方可见），经一次 16B **明文帧**发到
// server（种子是秘密：线上明文发种子 = 把秘密交给信道——M2 sim/
// loopback 域内接受；**安全信道接入是 M3 计划项**，头注如实声明）。
// 种子保密性依赖传输信道保密性（与 sk 等价的安全域——sk 从不上信道，
// mask seed 走信道的差异如实声明：信道窃听者可消除掩码读出
// <x>_c·W ——但该值对窃听者本就可从密文域推知范畴之外，实际泄露面
// = client 份额 x 的内积值。**M3 待办：mask seed 经公钥加密上行**
// （Enc_pk(seed) 一次）或掩码 m_j 逐值线上密文化）。M2 参考实现
// 接受此已知限制（sim 半诚实模型内无窃听者）。
//
// 定点语义：同 matmul_ot——y 输出是 x·W 的原环积份额，截断归调用链
// （trunc_share）。
//
// 份额随机化注记：x 份额是均匀 Z64 环元素——本后端加密的是**有界
// 定点值**，故要求调用方传入的 x 份额在值域内（本后端的**输入契约
// 修订**：kShare 输入的份额语义在 HE 后端收紧为有界份额——调用方
// （sim/bench）以有界 mask 拆分（mask 域 < 2^20）；与 matmul_ot 的
// 全环份额兼容性差异如实记录：两后端对同一 InputArg 的值域假设不同
// （ot：无界 Z64；he：有界定点），值域检查在 encrypt 侧强制
// （kInvalidArgument 拒绝超域）——错误码可区分、不静默）。
//
// 注册：SCL_REGISTER_BACKEND("matmul", "he", ...)（cpp 文件尾）；
// meta：SecurityLevel = kSemiHonest、auth_compat = kPlain。
#ifndef SHAREA_OPS_BACKENDS_HE_MATMUL_HE_H_
#define SHAREA_OPS_BACKENDS_HE_MATMUL_HE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "crypto/he/he_bfv.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops::backends {

// MatMulHeBackend：("matmul", "he") 后端（BFV 密文×明文，M2 参考实现）。
//
// 生命周期：工厂构造 → bind(&MatMulShape) → offline（密钥协商 + 参数
// 推导）→ online（可多次：每次一份新输入；密钥复用）。
// **线程契约**：一个实例属一方的一个调用线程（HeContext 内 SEAL 对象
// 非线程安全；matmul_ot 同契约）。
class MatMulHeBackend final : public IBackendKernel {
 public:
  MatMulHeBackend() noexcept = default;
  ~MatMulHeBackend() override = default;
  MatMulHeBackend(const MatMulHeBackend&) = delete;
  MatMulHeBackend& operator=(const MatMulHeBackend&) = delete;

  [[nodiscard]] Status bind(const void* params) override;

  // 密钥协商（client keygen → 线上公钥 → server 载入；server W 份额
  // 视角记录）。值域推导在此校验（K 超打包上限报 kUnsupported）。
  [[nodiscard]] Status offline(PartyCtx& ctx, MaterialPool& pool) override;

  // 在线：头注协议（M 密文上行 + M 密文下行 + 掩码份额本地）。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx, const InputArg* args,
                                                  std::size_t n) override;

  [[nodiscard]] BackendMeta meta() const override;

 private:
  std::uint32_t m_m = 0;
  std::uint32_t m_k = 0;
  std::uint32_t m_n = 0;
  bool m_offline_done = false;
  std::unique_ptr<crypto::he::HeContext> m_he;  // 本方 HE 上下文
  std::unique_ptr<sharea::SecretVec> m_seed;      // 掩码种子（双方一致，§4.2）
};

}  // namespace sharea::ops::backends

#endif  // SHAREA_OPS_BACKENDS_HE_MATMUL_HE_H_
