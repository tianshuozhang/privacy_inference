// crypto/garble/millionaire.cpp —— Millionaires' 协议实现（GC 比较门包装）
// （development-plan.md §6.3-5；协议见 millionaire.h 头注）
#include "crypto/garble/millionaire.h"

#include <cstring>
#include <vector>

namespace sharea::crypto::garble {

// ---- MillionaireGarbler::setup ----
Status MillionaireGarbler::setup(std::uint64_t a, std::size_t d,
                                 sharea::crypto::prg::Prg& prg,
                                 GarbledCircuit* gc,
                                 sharea::SecretVec* active_labels_a,
                                 sharea::SecretVec* active_labels_const) {
  if (gc == nullptr || active_labels_a == nullptr ||
      active_labels_const == nullptr || d == 0 || d > 64) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "millionaire garbler: bad args"});
  }
  m_a = a;
  m_d = d;

  // 构造电路。
  std::uint32_t out_wire = 0, num_wires = 0;
  std::vector<GateDesc> gates =
      Garbler::build_compare_circuit(d, out_wire, num_wires);
  const std::size_t num_inputs = 2 * d;

  // garble。
  Garbler garbler;
  Status st = garbler.garble(gates, out_wire, num_wires, num_inputs, prg, gc);
  if (st.is_err()) {
    return st;
  }

  // a 的 active labels（线 0..d-1）。
  active_labels_a->resize(d * kLabelWords);
  for (std::size_t i = 0; i < d; ++i) {
    const std::uint8_t bit = static_cast<std::uint8_t>((a >> i) & 1u);
    const std::uint64_t* src = bit
        ? gc->labels1().data() + i * kLabelWords
        : gc->labels0().data() + i * kLabelWords;
    (*active_labels_a)[i * kLabelWords + 0] = src[0];
    (*active_labels_a)[i * kLabelWords + 1] = src[1];
  }

  // 常量线 active labels（线 2d=eq_init=1, 2d+1=lt_init=0, 2d+2=const1=1）。
  active_labels_const->resize(3 * kLabelWords);
  const std::uint8_t const_bits[3] = {1, 0, 1};  // eq_init, lt_init, const1
  for (std::size_t i = 0; i < 3; ++i) {
    const std::uint32_t wire = static_cast<std::uint32_t>(2 * d + i);
    const std::uint64_t* src = const_bits[i]
        ? gc->labels1().data() + wire * kLabelWords
        : gc->labels0().data() + wire * kLabelWords;
    (*active_labels_const)[i * kLabelWords + 0] = src[0];
    (*active_labels_const)[i * kLabelWords + 1] = src[1];
  }

  return Status::ok();
}

// ---- MillionaireEvaluator::evaluate ----
Status MillionaireEvaluator::evaluate(std::uint64_t b, std::size_t d,
                                      const GarbledCircuit& gc,
                                      const sharea::SecretVec& active_labels_all,
                                      std::uint8_t* result) {
  if (result == nullptr || d == 0 || d > 64) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "millionaire evaluator: bad args"});
  }
  m_b = b;
  m_d = d;

  // active_labels_all 应含全线 active label（前 2d input + 3 常量 + 中间线 0）。
  //   简化：直接调 Evaluator::eval（active_labels_all 覆盖 num_wires）。
  Evaluator evaluator;
  sharea::SecretVec out_label;
  Status st = evaluator.eval(gc, active_labels_all, &out_label);
  if (st.is_err()) {
    return st;
  }

  *result = Evaluator::decode_bit(out_label.data());
  return Status::ok();
}

}  // namespace sharea::crypto::garble
