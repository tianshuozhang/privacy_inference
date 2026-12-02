// crypto/garble/half_gate.cpp —— 半门混淆电路实现（ZRE15 思想自实现）
// （development-plan.md §6.3-5；构造/CT 决策见 half_gate.h 头注）
//
// ============ 实现路径（简化 4-row garbled AND，正确性优先） ============
// 4-row garbled AND（不去重，最直接正确性路径）：
//   garbler：对每个 (a,b) 组合产密文 row[4]：
//     row[0] = H(L_a^0, L_b^0) ⊕ L_o^{真值(0,0)}
//     row[1] = H(L_a^0, L_b^1) ⊕ L_o^{真值(0,1)}
//     row[2] = H(L_a^1, L_b^0) ⊕ L_o^{真值(1,0)}
//     row[3] = H(L_a^1, L_b^1) ⊕ L_o^{真值(1,1)}
//   evaluator：持 L_a^{x_a}、L_b^{x_b}，idx = (x_a<<1)|x_b，解
//     L_o = H(L_a, L_b) ⊕ row[idx]。
//
//   Free-XOR：L^1 = L^0 ⊕ R（R 全局随机，LSB=1 保证 decode bit 互补）。
//   NOT 门 = XOR(a, const1)：零通信，L_¬a = L_a ⊕ L_const1 = L_a ⊕ L^1_{const1}
//     = L_a ⊕ (L^0_{const1} ⊕ R) = L_a ⊕ R （若 const1 的零 label 任意，
//     XOR const1 的 active label = L_a ⊕ L_const1^{1} = L_a ⊕ L_const1^0 ⊕ R）。
//     XOR 门的 active label = L_a ⊕ L_b（两 active label XOR）。
//   XOR 门零通信：L_out = L_a ⊕ L_b（active label XOR，无需密文行）。
//
// ============ CT 决策（登记 ct-inventory.md） ============
// garble：label 选择分支于明文真值（garbler 知全部输入）——非秘密分支，豁免。
// eval：row 选择分支于 evaluator 的 input bit（evaluator 知自己输入）——
//   非秘密分支（与 OT receiver open 的 r_i 公开索引同口径），豁免。
//   row 索引 idx = (x_a<<1)|x_b，x_a/x_b 对 evaluator 已知（自己持的输入）。
#include "crypto/garble/half_gate.h"

#include <cstring>
#include <utility>
#include <vector>

#include "crypto/prg/aes_ref.h"  // AES 单块（hash 用）

namespace sharea::crypto::garble {

namespace {

// ---- label 工具（128-bit = 2×uint64）----

// label hash：H(la, lb) = AES_{la}(lb)（128-bit AES，la 作密钥、lb 作明文）。
//   AES key expand + encrypt。
void hash_pair(const std::uint64_t* la, const std::uint64_t* lb,
               std::uint64_t* out) noexcept {
  std::uint8_t key_bytes[kLabelBytes];
  std::uint8_t in_bytes[kLabelBytes];
  std::memcpy(key_bytes, la, kLabelBytes);
  std::memcpy(in_bytes, lb, kLabelBytes);
  sharea::crypto::prg::Aes128RoundKeys rk =
      sharea::crypto::prg::Aes128RoundKeys::expand(key_bytes);
  std::uint8_t enc[kLabelBytes];
  sharea::crypto::prg::aes128_encrypt_block_ref(rk, in_bytes, enc);
  std::memcpy(out, enc, kLabelBytes);
}

// XOR 两个 label。
void xor_label(const std::uint64_t* a, const std::uint64_t* b,
               std::uint64_t* out) noexcept {
  out[0] = a[0] ^ b[0];
  out[1] = a[1] ^ b[1];
}

}  // namespace

// ---- 比较电路构造（build_compare_circuit）----
std::vector<GateDesc> Garbler::build_compare_circuit(std::size_t d,
                                                      std::uint32_t& out_wire,
                                                      std::uint32_t& num_wires) {
  // 输入线：0..d-1 (a: a_0=LSB..a_{d-1}=MSB), d..2d-1 (b: b_0=LSB..b_{d-1}=MSB)。
  // 常量线：2d = eq_init（值=1）, 2d+1 = lt_init（值=0）, 2d+2 = const1（值=1）。
  // 中间线从 2d+3 起分配。
  std::vector<GateDesc> gates;
  std::uint32_t next_wire = static_cast<std::uint32_t>(2 * d + 3);
  std::uint32_t eq_wire = static_cast<std::uint32_t>(2 * d);
  std::uint32_t lt_wire = static_cast<std::uint32_t>(2 * d + 1);
  const std::uint32_t const1_wire = static_cast<std::uint32_t>(2 * d + 2);

  // MSB-first：i = d-1 downto 0。
  for (std::size_t i = d; i-- > 0;) {
    const std::uint32_t a_i = static_cast<std::uint32_t>(i);
    const std::uint32_t b_i = static_cast<std::uint32_t>(d + i);

    // xb = a_i ⊕ b_i（XOR）。
    const std::uint32_t xb_wire = next_wire++;
    gates.push_back({GateType::kXor, a_i, b_i, xb_wire});

    // ne = ¬xb = xb ⊕ const1（XOR）。
    const std::uint32_t ne_wire = next_wire++;
    gates.push_back({GateType::kXor, xb_wire, const1_wire, ne_wire});

    // eq_new = eq ∧ ne（AND）。
    const std::uint32_t eq_new_wire = next_wire++;
    gates.push_back({GateType::kAnd, eq_wire, ne_wire, eq_new_wire});

    // a_i_neg = ¬a_i = a_i ⊕ const1（XOR）。
    const std::uint32_t a_i_neg_wire = next_wire++;
    gates.push_back({GateType::kXor, a_i, const1_wire, a_i_neg_wire});

    // a_lt_b = a_i_neg ∧ b_i（AND：¬a_i ∧ b_i = 本位 a<b）。
    const std::uint32_t a_lt_b_wire = next_wire++;
    gates.push_back({GateType::kAnd, a_i_neg_wire, b_i, a_lt_b_wire});

    // gated_a_lt_b = eq ∧ a_lt_b（AND：前缀相等时才累加本位 a<b）。
    const std::uint32_t gated_wire = next_wire++;
    gates.push_back({GateType::kAnd, eq_wire, a_lt_b_wire, gated_wire});

    // lt_new = lt ∨ gated_a_lt_b（OR = ¬(¬lt ∧ ¬gated)）。
    const std::uint32_t lt_neg_wire = next_wire++;
    gates.push_back({GateType::kXor, lt_wire, const1_wire, lt_neg_wire});
    const std::uint32_t gated_neg_wire = next_wire++;
    gates.push_back({GateType::kXor, gated_wire, const1_wire, gated_neg_wire});
    const std::uint32_t both_neg_wire = next_wire++;
    gates.push_back({GateType::kAnd, lt_neg_wire, gated_neg_wire, both_neg_wire});
    const std::uint32_t lt_new_wire = next_wire++;
    gates.push_back({GateType::kXor, both_neg_wire, const1_wire, lt_new_wire});

    eq_wire = eq_new_wire;
    lt_wire = lt_new_wire;
  }

  out_wire = lt_wire;
  num_wires = next_wire;
  return gates;
}

// ---- garble ----
Status Garbler::garble(const std::vector<GateDesc>& gates,
                       std::uint32_t out_wire, std::uint32_t num_wires,
                       std::size_t num_inputs,
                       sharea::crypto::prg::Prg& prg,
                       GarbledCircuit* gc) {
  if (gc == nullptr || num_wires == 0) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "garble: null gc or zero wires"});
  }

  // 全局 R（128-bit，LSB=1 保证 decode bit 互补）。
  std::uint64_t R[kLabelWords];
  prg.fill(R, kLabelWords);
  R[0] |= 1u;  // LSB=1

  // 分配全线 label：零 label = Prg 随机（LSB 清零——decoding bit 约定：
  //   L^0 的 LSB=0，L^1 的 LSB=1（因 R 的 LSB=1）→ active label 的 LSB =
  //   bit 值，evaluator 可直接 decode）。
  sharea::SecretVec labels0(num_wires * kLabelWords, 0);
  sharea::SecretVec labels1(num_wires * kLabelWords, 0);
  prg.fill(labels0.data(), num_wires * kLabelWords);
  for (std::uint32_t w = 0; w < num_wires; ++w) {
    // L^0 的 LSB 清零（decoding bit 约定）。
    labels0[w * kLabelWords + 0] &= ~1ULL;
    labels1[w * kLabelWords + 0] = labels0[w * kLabelWords + 0] ^ R[0];
    labels1[w * kLabelWords + 1] = labels0[w * kLabelWords + 1] ^ R[1];
  }

  // 密文行（AND 门各 4 行，XOR 门 0 行）。
  sharea::SecretVec rows;
  rows.reserve(gates.size() * 4 * kLabelWords);

  // 逐门 garble。
  for (const GateDesc& g : gates) {
    if (g.type == GateType::kXor) {
      // XOR 门：L_out^0 = L_a^0 ⊕ L_b^0（零通信，无密文行）。
      const std::uint64_t* la0 = labels0.data() + g.in0 * kLabelWords;
      const std::uint64_t* lb0 = labels0.data() + g.in1 * kLabelWords;
      labels0[g.out * kLabelWords + 0] = la0[0] ^ lb0[0];
      labels0[g.out * kLabelWords + 1] = la0[1] ^ lb0[1];
      labels1[g.out * kLabelWords + 0] = labels0[g.out * kLabelWords + 0] ^ R[0];
      labels1[g.out * kLabelWords + 1] = labels0[g.out * kLabelWords + 1] ^ R[1];
      continue;
    }

    // AND 门：4-row garble。
    // AND 真值表：out = a∧b。
    const std::uint64_t* la0 = labels0.data() + g.in0 * kLabelWords;
    const std::uint64_t* lb0 = labels0.data() + g.in1 * kLabelWords;
    const std::uint64_t* la1 = labels1.data() + g.in0 * kLabelWords;
    const std::uint64_t* lb1 = labels1.data() + g.in1 * kLabelWords;
    const std::uint64_t* lo0 = labels0.data() + g.out * kLabelWords;
    const std::uint64_t* lo1 = labels1.data() + g.out * kLabelWords;

    // 真值表（AND）。
    const std::uint8_t truth[4] = {0, 0, 0, 1};
    const std::uint64_t* la_arr[4] = {la0, la0, la1, la1};
    const std::uint64_t* lb_arr[4] = {lb0, lb1, lb0, lb1};

    for (int r = 0; r < 4; ++r) {
      std::uint64_t h[kLabelWords];
      hash_pair(la_arr[r], lb_arr[r], h);
      const std::uint64_t* lo = truth[r] ? lo1 : lo0;
      std::uint64_t row[kLabelWords];
      xor_label(h, lo, row);
      rows.push_back(row[0]);
      rows.push_back(row[1]);
    }
  }

  gc->set_gates(gates);
  gc->set_rows(std::move(rows));
  gc->set_labels0(std::move(labels0));
  gc->set_labels1(std::move(labels1));
  gc->set_out_wire(out_wire);
  gc->set_num_wires(num_wires);
  gc->set_num_inputs(num_inputs);
  return Status::ok();
}

// ---- encode ----
Status Garbler::encode(const GarbledCircuit& gc,
                       const std::uint8_t* input_bits,
                       sharea::SecretVec* active_labels) const {
  if (active_labels == nullptr || input_bits == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "encode: null args"});
  }
  const std::size_t n = gc.num_wires();
  active_labels->resize(n * kLabelWords);
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t* src = (input_bits[i] & 1u)
        ? gc.labels1().data() + i * kLabelWords
        : gc.labels0().data() + i * kLabelWords;
    (*active_labels)[i * kLabelWords + 0] = src[0];
    (*active_labels)[i * kLabelWords + 1] = src[1];
  }
  return Status::ok();
}

// ---- Evaluator::eval ----
Status Evaluator::eval(const GarbledCircuit& gc,
                       const sharea::SecretVec& active_labels,
                       sharea::SecretVec* out_label) {
  if (out_label == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "eval: null out"});
  }
  const std::size_t n = gc.num_wires();
  if (active_labels.size() < n * kLabelWords) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "eval: active_labels too short"});
  }

  // eval 线 active label 表（从 input active labels 起逐门求值）。
  sharea::SecretVec wire_labels(n * kLabelWords, 0);
  // 输入线 + 常量线：从 active_labels 拷贝（前 num_wires 个）。
  for (std::size_t i = 0; i < n; ++i) {
    wire_labels[i * kLabelWords + 0] = active_labels[i * kLabelWords + 0];
    wire_labels[i * kLabelWords + 1] = active_labels[i * kLabelWords + 1];
  }

  // 密文行游标（AND 门各 4 行，按门序）。
  std::size_t row_gate = 0;  // 已消费的 AND 门数（×4 = 行基址偏移）

  for (const GateDesc& g : gc.gates()) {
    const std::uint64_t* la = wire_labels.data() + g.in0 * kLabelWords;
    const std::uint64_t* lb = wire_labels.data() + g.in1 * kLabelWords;

    if (g.type == GateType::kXor) {
      // XOR：L_out = L_a ⊕ L_b（零通信）。
      wire_labels[g.out * kLabelWords + 0] = la[0] ^ lb[0];
      wire_labels[g.out * kLabelWords + 1] = la[1] ^ lb[1];
      continue;
    }

    // AND：解 4-row 中的对应行。
    //   evaluator 按 (x_a, x_b) 选 row——x_a/x_b 对 evaluator 已知
    //   （active label 的 LSB = bit 值，因 R 的 LSB=1）。
    const std::uint8_t x_a = static_cast<std::uint8_t>(la[0] & 1u);
    const std::uint8_t x_b = static_cast<std::uint8_t>(lb[0] & 1u);
    const std::size_t idx = static_cast<std::size_t>((x_a << 1) | x_b);  // 0..3

    // 解密：L_o = H(L_a, L_b) ⊕ row[idx]。
    std::uint64_t h[kLabelWords];
    hash_pair(la, lb, h);
    const std::uint64_t* row_base =
        gc.rows().data() + row_gate * 4 * kLabelWords;
    const std::uint64_t* row = row_base + idx * kLabelWords;
    wire_labels[g.out * kLabelWords + 0] = h[0] ^ row[0];
    wire_labels[g.out * kLabelWords + 1] = h[1] ^ row[1];

    ++row_gate;
  }

  // 输出线 active label。
  out_label->resize(kLabelWords);
  (*out_label)[0] = wire_labels[gc.out_wire_id() * kLabelWords + 0];
  (*out_label)[1] = wire_labels[gc.out_wire_id() * kLabelWords + 1];
  return Status::ok();
}

// ---- compare_joint（单进程联合，供测试）----
Status compare_joint(std::uint64_t a, std::uint64_t b, std::size_t d,
                     sharea::crypto::prg::Prg& prg, std::uint8_t* result) {
  if (result == nullptr || d == 0 || d > 64) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "compare_joint: bad args"});
  }

  // 构造电路。
  std::uint32_t out_wire = 0, num_wires = 0;
  std::vector<GateDesc> gates =
      Garbler::build_compare_circuit(d, out_wire, num_wires);

  const std::size_t num_inputs = 2 * d;

  // garble（label 全随机）。
  GarbledCircuit gc;
  Garbler garbler;
  Status st = garbler.garble(gates, out_wire, num_wires, num_inputs, prg, &gc);
  if (st.is_err()) {
    return st;
  }

  // input bits（全线）：a 的 d 位 + b 的 d 位 + 常量线（eq=1, lt=0, const1=1）。
  //   线 0..d-1 = a（LSB-first），线 d..2d-1 = b（LSB-first），
  //   线 2d = eq_init（1），2d+1 = lt_init（0），2d+2 = const1（1）。
  //   中间线 bit 值由电路求值决定（garbler 知全部——单进程联合测试用）。
  //   encode 需全线 bit——但中间线 bit 不在 input_bits 中。
  //   **encode 只需 input + 常量线的 active label**（中间线由 eval 求值）。
  //   但 encode 遍历 num_wires——中间线的 bit 未知。
  //   **修正**：encode 只编 input + 常量线（前 num_inputs + 3 个）；
  //   eval 从前 num_inputs + 3 个 active label 起逐门求值中间线。
  //   即 active_labels 只需前 (num_inputs + 3) 个，非全线。
  //   **再修正**：eval 当前从 active_labels 拷贝前 num_wires 个——
  //   若 active_labels 只有前 (num_inputs+3) 个，eval 会越界。
  //   **最终方案**：active_labels 长度 = num_wires（中间线填 0，eval 覆写）。
  //   encode 编前 (num_inputs+3) 个 active label，中间线填 0（eval 覆写）。

  std::vector<std::uint8_t> all_bits(num_wires, 0);
  for (std::size_t i = 0; i < d; ++i) {
    all_bits[i] = static_cast<std::uint8_t>((a >> i) & 1u);
    all_bits[d + i] = static_cast<std::uint8_t>((b >> i) & 1u);
  }
  // 常量线：eq_init=1, lt_init=0, const1=1。
  all_bits[2 * d] = 1;       // eq_init
  all_bits[2 * d + 1] = 0;   // lt_init
  all_bits[2 * d + 2] = 1;   // const1
  // 中间线 bit：garbler 不需填（encode 选 label 时——中间线的 active label
  //   由 eval 求值产生，encode 只对 input + 常量线有意义；中间线填 0 的
  //   active label 会被 eval 覆写——但 encode 会按 all_bits[i]=0 选 labels0，
  //   即中间线 active label = L^0（零 label）——eval 会覆写，无影响）。

  SecretVec active_labels;
  st = garbler.encode(gc, all_bits.data(), &active_labels);
  if (st.is_err()) {
    return st;
  }

  // eval。
  Evaluator evaluator;
  SecretVec out_label;
  st = evaluator.eval(gc, active_labels, &out_label);
  if (st.is_err()) {
    return st;
  }

  *result = Evaluator::decode_bit(out_label.data());
  return Status::ok();
}

}  // namespace sharea::crypto::garble
