// ops/backends/tee/tee_material.h —— M4-6.5-6 TEE 预处理物料源
// （TeeMaterialSource；development-plan.md §6.5-6/§2.3 tee 行/§7.2 tee 行）
//
// ============ NCS 环境约束下的落地口径（如实声明） ============
// NCS 无 SGX/TEE 硬件——按 §6.5-6 预案以**模拟 TEE**先行：
// 同一进程内的隔离生成模块 + **签名语义**（物料签名校验）。
// 真硬件（远程证明 attestation + 物料签名验证链）为部署文档事项。
// benchmark 输出标注 `simulated-tee`——不冒称真硬件结果（§10.7-2）。
//
// ============ 协议（模拟 TEE 物料源） ============
// **TeeModule（进程内隔离模块语义）**：物料生成（triple/截断 ρ 等）的
// 生成逻辑封装在独立类（调用方不可见内部状态）；每批物料附
// **MAC 签名** σ = MAC_α(handle_data)——α 为 TEE 内部主密钥
// （派生自部署种子，进程内私有）。
// **TeeMaterialSource**：IMaterialSource 实现——acquire 时生成物料并
// 附签名；**验证钩**（verify_signature）：消费方校验 σ（防进程内其他
// 代码伪造物料——模拟 TEE 的隔离语义边界）。
// **生产部署形态**（真 TEE）：TeeModule 跑在 enclave 内，签名换远程
// 证明 quote + 密钥签名；Source 经 RPC 取 enclave 产物——接口不变
// （机制三落点：在线阶段代码完全不变）。
#ifndef SHAREA_OPS_BACKENDS_TEE_TEE_MATERIAL_H_
#define SHAREA_OPS_BACKENDS_TEE_TEE_MATERIAL_H_

#include <cstdint>

#include "registry/material.h"
#include "utils/result.h"

namespace sharea::ops::backends::tee {

// ---- 模拟 TEE 物料签名算法（MAC_α(data) 简化 = 逐元素乘加链）----
// α：TEE 内部主密钥（部署种子派生——进程内私有；真 TEE 换硬件密钥）。
// 生成侧（TeeModule 内）与验证侧（同模块 verify——模拟口径：验证经
// 同一模块的接口，非模块外可达 α）。
std::uint64_t tee_mac_signature(const std::uint64_t* data, std::size_t n,
                                 std::uint64_t alpha);

// ---- TeeMaterialSource：IMaterialSource 的 TEE 预处理实现 ----
// 物料类型委托（triple/trunc 等生成逻辑）：构造时注册生成器回调
// （type -> generator(Prg&, shape)）——与 LocalMaterialSource 同契约
// （§5.3 机制三：生成侧归后端层，runtime 只透传）。
class TeeMaterialSource : public sharea::IMaterialSource {
 public:
  // 部署种子派生 TEE 主密钥 α + 内部 Prg 域（derive_child 隔离）。
  explicit TeeMaterialSource(std::uint64_t deploy_seed);

  ~TeeMaterialSource() override;

  Result<MaterialHandle> acquire(MaterialTypeId type,
                                  const Shape& shape) override;

  // 签名校验（消费方钩）：handle 的 mac_placeholder 字段 == 签名
  // （生成时写入 mac_placeholder——机制三 [M4] 预留字段的正式启用）。
  // 失败 kVerificationFailed（消息不含数据内容 §4.8）。
  static Status verify_signature(const MaterialHandle& handle,
                                  std::uint64_t alpha);

 private:
  std::uint64_t m_alpha;  // TEE 主密钥（进程内私有——模拟隔离语义）
};

}  // namespace sharea::ops::backends::tee

#endif  // SHAREA_OPS_BACKENDS_TEE_TEE_MATERIAL_H_
