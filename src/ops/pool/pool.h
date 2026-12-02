// ops/pool/pool.h —— SecureAvgPool 用户 API 壳（development-plan.md §6.3-4
// "AvgPool（加法+数乘，纯 share 代数）"；coding-standard.md §4.7）
//
// 职责宪章（§5.2）：同 matmul/conv 壳（shape 校验、share 代数编排；零 crypto）。
// AvgPool 是纯 share 代数算子（窗口内加法份额域本地相加 + 除以窗口大小——
// 均无秘密乘法），**不经 backend 注册表**（无协议交互语义；与 matmul/relu 的
// "协议×算子组合体"不同：AvgPool 的除法两条路径都是 share 层既有原语）。
//
// ============ 除以窗口大小的两条路径（精度语义，任务书要求文档化）============
// 设窗口元素数 k = k_h·k_w：
// 1) **k 为 2 的幂**：trunc 协议截 log2(k) 位（= floor(sum / k)，**零误差**——
//    2 幂截断的 floor 语义即精确除法）。注意份额不能单方直接右移（低位是
//    两方份额之和，单方右移丢失进位）——必须走截断协议（在线 1 轮）；
//    floor 语义对负数向 −∞ 取整（与 truncation.h 一致），oracle 对拍口径
//    用算术右移。
// 2) **k 非 2 的幂**：sum·inv_k（公开常数数乘，本地）+ trunc s 位（在线 1 轮）。
//    inv_k = round(2^s/k)（定点 s 编码的实数倒数，公开常数）。协议语义：
//    y = floor(sum·inv_k / 2^s)；与真实 avg = sum/k 的偏差 < 1 + |sum|/2^(s+1)
//    （inv_k 的 0.5 舍入误差放大 + 截断 floor 误差 1——标准定点除法口径，
//    CrypTen/Cheetah 同路线）。对拍口径：oracle 用**同一 inv_k 公式**计算
//    期望值 -> exact-match（语义对拍）；与真实 avg 的偏差单独断言上界
//    （推导见 pool.cpp 文件头）。
// 两路径都需要 trunc 物料（s 位：路径 2；log2(k) 位：路径 1——物料类型
// 按位数的 trunc_material_type(位数) 区分，与 conv/fc 链共用物料体系）。
//
// ============ 接口预留：MaxPool（M2 后续任务占位）============
// MaxPool 需要比较协议（逐对比较——§2.2 非线性层表：fss/gc/ss3pc 后端的
// 事），不是本任务范围；本头不定义 MaxPool 壳（避免死接口），M2 §6.3-5
// GC 比较后端落地后新增 ops/pool 的 SecureMaxPool（接口形态将参考本壳）。
//
// 用户视角：
//   SecureAvgPool pool(PoolParams{...});
//   pool.offline(ctx);   // trunc 物料预检（两路径均需，见上）
//   auto y = pool.online(ctx, {InputArg(x_share)});
//   // y：[C, out_h, out_w] 份额（定点 s 域——avg 语义）。
#ifndef SHAREA_OPS_POOL_POOL_H_
#define SHAREA_OPS_POOL_POOL_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "runtime/party_ctx.h"
#include "share/erased.h"
#include "utils/result.h"

namespace sharea::ops {

// PoolParams：AvgPool 的形状/步长参数（M2：stride=kernel 的重叠池化是
// 后续扩展；本任务 stride=k_h/k_w 的标准不重叠池化 + 任意窗口形状）。
struct PoolParams {
  std::uint32_t channels = 0;  // C
  std::uint32_t in_h = 0;
  std::uint32_t in_w = 0;
  std::uint32_t k_h = 0;  // 窗口高
  std::uint32_t k_w = 0;  // 窗口宽
};

// SecureAvgPool：平均池化壳（纯 share 代数，无 backend kernel）。
class SecureAvgPool {
 public:
  explicit SecureAvgPool(PoolParams params) noexcept;

  ~SecureAvgPool() = default;
  SecureAvgPool(const SecureAvgPool&) = delete;
  SecureAvgPool& operator=(const SecureAvgPool&) = delete;
  SecureAvgPool(SecureAvgPool&&) noexcept = default;
  SecureAvgPool& operator=(SecureAvgPool&&) noexcept = default;

  bool valid() const noexcept { return m_valid; }
  std::uint32_t out_h() const noexcept { return m_valid ? m_out_h : 0; }
  std::uint32_t out_w() const noexcept { return m_valid ? m_out_w : 0; }

  // 离线阶段：trunc 物料预检（两路径均需——位数见头注；预检语义同
  // matmul-ot offline：不足不报错，online 首报 shortage，入池由部署方编排）。
  [[nodiscard]] Status offline(PartyCtx& ctx);

  // 在线阶段：窗口加法（本地）→ 除以 k（2 幂右移本地 / 非 2 幂乘倒数 +
  // trunc 1 轮）。输入：args[0] = x：kShare（C·H·W 元素）。
  // 返回：单元素 vector{y 份额（C·out_h·out_w，行主序 [c][oh][ow]）}。
  [[nodiscard]] Result<std::vector<Share>> online(PartyCtx& ctx,
                                                  std::vector<InputArg> args);

  // 窗口元素数 k = k_h·k_w（公开值；测试/对拍用）。
  std::uint32_t window_elems() const noexcept { return m_valid ? m_k : 0; }

 private:
  PoolParams m_params;
  std::uint32_t m_out_h = 0;
  std::uint32_t m_out_w = 0;
  std::uint32_t m_k = 0;  // k_h·k_w
  bool m_valid = false;
};

}  // namespace sharea::ops

#endif  // SHAREA_OPS_POOL_POOL_H_
