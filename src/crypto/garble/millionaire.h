// crypto/garble/millionaire.h —— Millionaires' 协议（GC 比较门包装）
// （development-plan.md §2.2 非线性层 gc 后端、§6.3-5；
// coding-standard.md §4.1/§4.2/§4.7 双视角）
//
// 职责宪章（§5.2）：crypto/garble 的 Millionaires' 包装——garbler 持 a 份额、
// evaluator 持 b 份额，经 garble+eval 得 a<b 的双方份额（dReLU 语义）。
// **不知道 ReLU 是什么**（只产比较结果的份额，乘法归 ops/backends/gc）。
//
// ============ 协议（Millionaires' via GC，semi-honest，1 轮） ============
// 输入：a（garbler 持，d-bit）、b（evaluator 持，d-bit）。
// 输出：a<b 的指示位 d 的双方加法份额（d_0 + d_1 = [a<b] mod 2^64）。
//
// 步骤：
//   1. Garbler 构造比较电路 C（build_compare_circuit(d)），garble 产
//      GarbledCircuit gc（密文表 rows + 全线 label 对）。
//   2. Garbler → Evaluator 传输：
//      a) 电路拓扑 gates + out_wire + num_wires + num_inputs（公开）；
//      b) 密文表 rows（秘密——但 GC 安全性保证 evaluator 不含 label 对时
//         无法解无关 row）；
//      c) 常量线 active label（eq_init/lt_init/const1——值公开，label 公开传）；
//      d) b 的 active label（evaluator 知 b，但 label 对由 garbler 产——
//         真实协议经 OT 让 evaluator 按 b_i 选 b_i 的 label；本简化：garbler
//         直接传 b 的 active label——单进程测试用，真实 OT 传 M2+）。
//      e) a 的 active label：garbler 知 a，选 a 的 active label——但 a 是
//         garbler 秘密，不应传 evaluator。**真实协议**：a 的 label 对经 OT
//         让 evaluator 按 a_i 选——但 a_i 是 garbler 秘密，evaluator 不知。
//         **Millionaires' 正确语义**：garbler 持 a 的明文 bit，选 a 的
//         active label 编码进 circuit——但 evaluator 不知 a 的值。
//         **标准 Millionaires' GC**：双方各持一个数，garbler 不知 evaluator
//         的 b、evaluator 不知 garbler 的 a。garbler garble 电路（不知 b），
//         把 gc + a 的 active label 传给 evaluator，evaluator 持 b 的
//         active label（经 OT 从 garbler 取 b 的 label 对按 b_i 选），
//         eval 电路得 output label → decode 得 [a<b]。
//         **关键**：garbler 知 a（选 a active label），但不知 b；evaluator
//         知 b（经 OT 取 b label），不知 a。a 的 active label 传给 evaluator
//         不泄露 a（GC 安全性：label 不可区分，evaluator 只用其解密对应 row）。
//   3. Evaluator eval 电路，得 output active label。
//   4. decode：output bit = LSB(active label)（garbler 保证 R 的 LSB=1）。
//      **份额化**：evaluator 得 [a<b] 明文 bit；但协议需双方份额。
//      **份额构造**：garbler 选随机 r ∈ {0,1}，d_0 = r（garbler 份额），
//      d_1 = [a<b] ⊕ r（evaluator 份额——evaluator 知 [a<b]，加 garbler
//      公开的 r 即得份额）。但 r 公开传 evaluator 会泄露 [a<b] 给 evaluator
//      （evaluator 已知 [a<b]——GC Millionaires' 中 evaluator 得明文结果）。
//      **标准做法**：evaluator 得明文 [a<b]（GC 的输出只给 evaluator），
//      garbler 不知结果。若需双方份额：evaluator 把 [a<b] 份额化传 garbler
//      一份（但 evaluator 已知明文——semi-honest 下 garbler 信任 evaluator
//      的份额化）。**本实现简化**：evaluator 得明文 [a<b]，构造份额：
//      d_1 = [a<b] + mask、d_0 = -mask（mask 随机，evaluator 选，传 d_0 给
//      garbler——但 evaluator 知 [a<b] 明文，semi-honest 下诚实份额化）。
//      **更简方案（本实现）**：compare_joint 返回明文 [a<b]（单进程测试用）；
//      ops/backends/gc 的 relu_gc 负责份额化（dealer 式：R 随机掩码，
//      w = x_u + R 公开，比较 w 与 α——与 relu_fss 同结构但用 GC 比较）。
//
// ============ 接口模式（纯缓冲区，同 iknp/dcf） ============
// crypto/garble 零上层依赖。Millionaires' 的 garbler/evaluator 步骤经
// 纯缓冲区 API：garbler 产 (circuit_bytes, labels_bytes)，evaluator 消费。
// 真实网络交换由调用方（ops/backends/gc）经 IChannel 传缓冲。
//
// 单进程联合入口 compare_joint 供测试直接调（见 half_gate.h）。
//
// ============ CT 决策（同 half_gate.h） ============
// garble/eval 均无秘密参与分支（garbler 知明文、evaluator 知自己输入），
// 豁免 SCL_CT。Millionaires' 协议层只编排（无新增 CT 面）。
#ifndef SHAREA_CRYPTO_GARBLE_MILLIONAIRE_H_
#define SHAREA_CRYPTO_GARBLE_MILLIONAIRE_H_

#include <cstddef>
#include <cstdint>

#include "crypto/garble/half_gate.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::garble {

// Millionaires' 默认位宽（64-bit 输入域）。
inline constexpr std::size_t kMillionaireBits = 64;

// MillionaireGarbler：garbler 侧（持 a，garble 电路 + 编码 active labels）。
class MillionaireGarbler {
public:
  MillionaireGarbler() noexcept = default;
  ~MillionaireGarbler() = default;
  MillionaireGarbler(const MillionaireGarbler&) = delete;
  MillionaireGarbler& operator=(const MillionaireGarbler&) = delete;
  MillionaireGarbler(MillionaireGarbler&&) noexcept = default;
  MillionaireGarbler& operator=(MillionaireGarbler&&) noexcept = default;

  // garble + encode：持 a（d-bit），产 GarbledCircuit + 全线 active labels。
  //   b 的 input bits 需 evaluator 提供——但 garbler 不知 b。
  //   **本简化接口**：garbler 产 gc + a 的 active labels + 常量线 labels
  //   （b 的 active label 由 evaluator 经 OT 取——本接口不实现 OT，
  //   单进程测试用 compare_joint 直接传全部）。
  //   prg：随机性（R + labels）。
  //   a：garbler 持的 d-bit 值。
  [[nodiscard]] Status setup(std::uint64_t a, std::size_t d,
                             sharea::crypto::prg::Prg& prg,
                             GarbledCircuit* gc,
                             sharea::SecretVec* active_labels_a,
                             sharea::SecretVec* active_labels_const);

  // 传输给 evaluator 的缓冲区构造（circuit 拓扑 + rows + 常量 label +
  //   b 的 label 对——供 OT 或直传）。
  //   **简化**：本接口直接暴露 gc（单进程用）；真实协议经序列化缓冲。
  //   序列化由调用方（ops/backends/gc）负责。

private:
  std::uint64_t m_a = 0;
  std::size_t m_d = 0;
};

// MillionaireEvaluator：evaluator 侧（持 b，eval 电路得 [a<b]）。
class MillionaireEvaluator {
public:
  MillionaireEvaluator() noexcept = default;
  ~MillionaireEvaluator() = default;
  MillionaireEvaluator(const MillionaireEvaluator&) = delete;
  MillionaireEvaluator& operator=(const MillionaireEvaluator&) = delete;
  MillionaireEvaluator(MillionaireEvaluator&&) noexcept = default;
  MillionaireEvaluator& operator=(MillionaireEvaluator&&) noexcept = default;

  // eval：持 b（d-bit），消费 gc + active labels（a + 常量 + b 的 active），
  //   得 output label → decode [a<b]。
  //   active_labels_all：全线 active labels（前 2d = a+b input，后 3 = 常量）。
  [[nodiscard]] Status evaluate(std::uint64_t b, std::size_t d,
                                const GarbledCircuit& gc,
                                const sharea::SecretVec& active_labels_all,
                                std::uint8_t* result);

private:
  std::uint64_t m_b = 0;
  std::size_t m_d = 0;
};

}  // namespace sharea::crypto::garble

#endif  // SHAREA_CRYPTO_GARBLE_MILLIONAIRE_H_
