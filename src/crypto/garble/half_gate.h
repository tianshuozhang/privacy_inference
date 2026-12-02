// crypto/garble/half_gate.h —— 半门混淆电路（Half-Gate Garbling）
// （development-plan.md §2.2 非线性层 gc 后端、§2.3 GC 自建半门、§6.3-5；
// coding-standard.md §4.1 garble label 选择路径 CT 分析、§4.2/§4.3、§8 双视角）
//
// 职责宪章（§5.2）：crypto/garble 提供半门 garble/evaluate 电路原语——
// **不知道 ReLU 是什么**（与 crypto/fss 的 DCF/DPF 同口径：只提供原语，
// 不组上层协议）。
//
// ============ 构造思想（Zahur-Rosulek-Evans 2015 半门技术，自实现） ============
// 半门（half-gate）garbling 的核心思想：AND 门可在双方各持一输入时，
// 经"半门"分解为两半（garbler 半 + evaluator 半），每半只需加密一个 label，
// 总体每 AND 门传输 1 个密文（Free-XOR 框架下，与传统 3-row/garbled row
// 相比通信降一半）。本实现只学思想自实现（不引第三方 GC 库——主文档 §2.3）。
//
// **Free-XOR**（Kolesnikov-Schneider'08）：全局随机偏移 R ∈ {0,1}^128；
// 每条线 W 的两 label 满足 L_W^1 = L_W^0 ⊕ R（约定 L_W^0 为"零 label"）。
// XOR 门零通信：L_out^0 = L_a^0 ⊕ L_b^0（两输入零 label XOR），evaluator
// 按 input bit 选择 L_a^{x_a}、L_b^{x_b} XOR 即得 L_out^{x_a⊕x_b}。
//
// **半门 AND**（ZRE15 思想）：严格半门单密文需 OT 传 b 的 label。
// 本实现采用**简化 4-row garbled AND**（正确性优先，通信量如实报告）：
//   garbler 产 4 条密文 row[4]（按真值表 (a,b) 组合各一），evaluator 按
//   (x_a, x_b) 解一条。通信量每 AND 门 4×16=64B（比传统 garbled-row 3×16=48B
//   多一行——去重优化 M2+；比严格半门 1×16B 多 3 行——OT 优化 M2+）。
//   正确性最直接（不去重、无 OT），通信量如实声明（§2.2 "gc 通信大"）。
//
// ============ 比较电路（d-bit a,b → a<b；Millionaires' 核心） ============
// 构造（位级比较，MSB-first 递归）：
//   设 a = a_{d-1}...a_0（a_0 = LSB）。逐位从 MSB 到 LSB：
//     eq = 1（初始，前缀相等）；lt = 0（初始）。
//     每层 i（MSB-first，i = d-1 downto 0）：
//       xb = a_i ⊕ b_i（XOR，零通信）
//       ne = ¬xb（NOT = XOR const1，零通信）
//       eq_new = eq ∧ ne（AND，4-row）
//       a_lt_b = ¬a_i ∧ b_i（NOT + AND，4-row）
//       lt_new = lt ∨ a_lt_b（OR = ¬(¬lt ∧ ¬a_lt_b)，NOT×2 + AND + NOT）
//       eq ← eq_new; lt ← lt_new
//   输出 = lt 线。
//   门数：每层 4 XOR（含 NOT）+ 4 AND（eq/a_lt_b/gated/both_neg）+ 1 XOR
//     （lt_new 的 NOT）≈ 9 门/层 × d 层。AND 门 4-row 密文，XOR/NOT 零通信。
//
// ============ ⚠ 已知局限（如实声明） ============
// 1. 4-row garbled AND（非严格半门单密文）——通信量 4×16B/门 vs 严格半门
//    1×16B/门；正确性完整，通信优化 M2+（登记 PROGRESS.md 债务）。
// 2. 半诚实安全（无 cut-and-choose 验证——主文档 §9 决策 6：M4 落地）。
// 3. 无第三方 GC 库（自建，参考半门思想）。
//
// ============ CT 决策（coding-standard §4.1；登记 ct-inventory.md） ============
// garble 的 label 选择路径——是否含秘密分支？
//   - garble 侧：label 选择分支于**明文真值**（garbler 知全部输入值），
//     非秘密分支 → 豁免 SCL_CT（与 Gen 侧同口径，dcf_gen 无 CT 标注）。
//   - eval 侧：row 选择分支于 evaluator 的 input bit（evaluator 知自己输入
//     明文 bit 值），非秘密分支（与 OT receiver open 的 r_i 公开索引同口径）。
//     row 索引 idx = (x_a<<1)|x_b，x_a/x_b 对 evaluator 已知。
//   - **结论**：garble/eval 均无秘密参与分支，豁免 SCL_CT 标注。
//     登记豁免理由于 ct-inventory.md。
//     **审查注意**：M4 恶意模型下若 evaluator 的 input bit 被攻击者操控，
//     row 选择可能泄露——semi-honest 下豁免成立（M4 重新评估）。
//
// ============ 双视角（coding-standard §4.7） ============
// Garbler（garble 侧）与 Evaluator（eval 侧）分别独立单测 + 联合一致性
// （真值表对拍 + d-bit 比较对拍明文）。
//
// ============ 接口模式（依赖方向，同 iknp/dcf） ============
// crypto/garble 零上层依赖（不 include runtime/channel/share/ops）。
// 纯缓冲区 API：garble 产 GarbledCircuit（密文 + 全线 label 对），eval 消费。
// 协议编排（Millionaires'）在 millionaire.h 包装，经调用方传缓冲。
#ifndef SHAREA_CRYPTO_GARBLE_HALF_GATE_H_
#define SHAREA_CRYPTO_GARBLE_HALF_GATE_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "crypto/prg/prg.h"  // SCL_CT_ANNOTATE 宏（虽豁免，保持头依赖一致性）
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::garble {

// 标签宽度（128-bit = 16 字节 = 2 uint64）。
inline constexpr std::size_t kLabelBytes = 16;
inline constexpr std::size_t kLabelWords = 2;  // uint64 字数

// 密文行宽度（与 label 同宽：hash(label) ⊕ out_label = 128-bit）。
inline constexpr std::size_t kGarbleRowBytes = kLabelBytes;

// 电路门类型。
enum class GateType : std::uint8_t {
  kAnd,  // a ∧ b（4-row 密文）
  kXor,  // a ⊕ b（Free-XOR 零通信）
};

// 门描述（输入线 id + 输出线 id + 类型）。
struct GateDesc {
  GateType type;
  std::uint32_t in0;  // 输入线 a
  std::uint32_t in1;  // 输入线 b
  std::uint32_t out;  // 输出线
};

// GarbledCircuit：garbler 产物（密文表 + 电路拓扑 + 全线 label 对）。
//
// **全线 label 对**：gc 持全部 wire 的 (L^0, L^1)——input 线供 encode 选
// active label；常量线（eq_init/lt_init/const1）的 active label 由 garbler
// 按"常量值"选定后公开给 evaluator（常量值公开 → 其 label 公开传，非 OT）。
// 中间线/输出线的 label 对：garbler 内部用（eval 不需——eval 只需 active
// label 推前序门 output）。**简化**：gc 持全线 label 对（开销 O(num_wires)，
// num_wires ~ 10d，可接受）。
//
// 布局（SecretVec 载荷，析构清零）：
//   - m_gates：门描述数组（拓扑，公开——非秘密）；
//   - m_rows：每 AND 门的 4 条密文行（XOR 门零密文）；
//   - m_labels0/m_labels1：全线零/一 label（num_wires × 2 words）；
//   - m_out_wire_id：输出线 id；
//   - m_num_wires：总线数；
//   - m_num_inputs：真实输入线数（a/b 的 2d 位；常量线在其后）。
class GarbledCircuit {
public:
  GarbledCircuit() noexcept = default;
  ~GarbledCircuit() = default;
  GarbledCircuit(const GarbledCircuit&) = delete;
  GarbledCircuit& operator=(const GarbledCircuit&) = delete;
  GarbledCircuit(GarbledCircuit&&) noexcept = default;
  GarbledCircuit& operator=(GarbledCircuit&&) noexcept = default;

  const std::vector<GateDesc>& gates() const noexcept { return m_gates; }
  // AND 门的密文行（每门 4 行 × 2 words；XOR 门无行）。
  const sharea::SecretVec& rows() const noexcept { return m_rows; }
  // 全线 label 对（num_wires × 2 words；析构清零）。
  const sharea::SecretVec& labels0() const noexcept { return m_labels0; }
  const sharea::SecretVec& labels1() const noexcept { return m_labels1; }
  std::uint32_t out_wire_id() const noexcept { return m_out_wire_id; }
  std::uint32_t num_wires() const noexcept { return m_num_wires; }
  std::size_t num_inputs() const noexcept { return m_num_inputs; }

  // 设置器（garble 过程填充；move 语义）。
  void set_gates(std::vector<GateDesc> g) noexcept { m_gates = std::move(g); }
  void set_rows(sharea::SecretVec r) noexcept { m_rows = std::move(r); }
  void set_labels0(sharea::SecretVec l) noexcept { m_labels0 = std::move(l); }
  void set_labels1(sharea::SecretVec l) noexcept { m_labels1 = std::move(l); }
  void set_out_wire(std::uint32_t id) noexcept { m_out_wire_id = id; }
  void set_num_wires(std::uint32_t n) noexcept { m_num_wires = n; }
  void set_num_inputs(std::size_t n) noexcept { m_num_inputs = n; }

private:
  std::vector<GateDesc> m_gates;   // 拓扑（公开）
  sharea::SecretVec m_rows;           // 密文行（秘密——含 hash 派生）
  sharea::SecretVec m_labels0;        // 全线零 label（秘密）
  sharea::SecretVec m_labels1;        // 全线一 label（秘密）
  std::uint32_t m_out_wire_id = 0;
  std::uint32_t m_num_wires = 0;
  std::size_t m_num_inputs = 0;
};

// Garbler：构造电路 + garble 产生 GarbledCircuit（双视角之一）。
class Garbler {
public:
  Garbler() noexcept = default;
  ~Garbler() = default;
  Garbler(const Garbler&) = delete;
  Garbler& operator=(const Garbler&) = delete;
  Garbler(Garbler&&) noexcept = default;
  Garbler& operator=(Garbler&&) noexcept = default;

  // 构造 d-bit 比较电路（a < b，MSB-first；输入线 0..2d-1：
  //   a 的 d 位 = 线 0..d-1（a_0=LSB..a_{d-1}=MSB），
  //   b 的 d 位 = 线 d..2d-1；
  //   常量线：2d = eq_init（值=1）、2d+1 = lt_init（值=0）、2d+2 = const1（值=1）；
  //   输出线 = 末尾 lt 线）。
  // 返回电路拓扑（gates + wire 计数 + out id）。
  static std::vector<GateDesc> build_compare_circuit(std::size_t d,
                                                      std::uint32_t& out_wire,
                                                      std::uint32_t& num_wires);

  // garble：给定电路拓扑，产 GarbledCircuit（全线 label + 密文行）。
  // prg：随机性来源（R + 各线 label）。
  //   **注**：input_bits 不入 garble（label 全随机 + R 偏移；input bit 值
  //   只在 encode 时选 active label）。
  [[nodiscard]] Status garble(const std::vector<GateDesc>& gates,
                              std::uint32_t out_wire, std::uint32_t num_wires,
                              std::size_t num_inputs,
                              sharea::crypto::prg::Prg& prg,
                              GarbledCircuit* gc);

  // encode：garbler 为 evaluator 产 active input labels。
  //   input_bits：num_wires 个 bit（全线——含常量线；常量线值由 garbler 固定）。
  //   返回 num_wires × 2 words（每线 active label）。
  //   真实协议：a 的 active label 经 OT 传（garbler 不知 evaluator 的 b）；
  //   常量线 active label 公开传（常量值公开）；b 的 active label 由
  //   evaluator 本地选（evaluator 知 b，但需 garbler 传 b 的 label 对——
  //   经 OT 让 evaluator 按 b_i 选）。本简化接口：单进程直接产全线 active。
  [[nodiscard]] Status encode(const GarbledCircuit& gc,
                              const std::uint8_t* input_bits,
                              sharea::SecretVec* active_labels) const;
};

// Evaluator：消费 GarbledCircuit + active input labels，求输出 label（双视角之二）。
class Evaluator {
public:
  Evaluator() noexcept = default;
  ~Evaluator() = default;
  Evaluator(const Evaluator&) = delete;
  Evaluator& operator=(const Evaluator&) = delete;
  Evaluator(Evaluator&&) noexcept = default;
  Evaluator& operator=(Evaluator&&) noexcept = default;

  // eval：求值电路，产出 output 线的 active label（2 words）。
  //   active_labels：num_wires × 2 words（全线 active label——input + 常量）。
  [[nodiscard]] Status eval(const GarbledCircuit& gc,
                            const sharea::SecretVec& active_labels,
                            sharea::SecretVec* out_label);

  // decode_bit：取 active label 的 LSB 作为 output bit。
  //   garble 时 R 的 LSB=1 → L^0 与 L^1 的 LSB 互补 → active label 的 LSB
  //   = output bit 值。
  static std::uint8_t decode_bit(const std::uint64_t* label) noexcept {
    return static_cast<std::uint8_t>(label[0] & 1u);
  }
};

// ============ Millionaires' 协议辅助（单进程联合，供测试） ============
// 比较 a < b（d-bit），返回 0/1（明文结果，供测试对拍）。
// garbler 持 a（d bit）、evaluator 持 b（d bit）；双方经 garble+eval 得
// a<b 的指示。本函数单进程内两侧同帧交换（无网络——真实协议经 IChannel
// 传 GarbledCircuit 的 rows + 常量 label + OT 传 a 的 label， millionaire.h
// 包装）。
[[nodiscard]] Status compare_joint(std::uint64_t a, std::uint64_t b,
                                   std::size_t d,
                                   sharea::crypto::prg::Prg& prg,
                                   std::uint8_t* result);

}  // namespace sharea::crypto::garble

#endif  // SHAREA_CRYPTO_GARBLE_HALF_GATE_H_
