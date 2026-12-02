// tests/garble_test.cc —— crypto/garble(半门 GC + Millionaires') 测试
// （development-plan.md §6.3-5、coding-standard §8 双视角）
//
// 独立 assert main 风格。覆盖：
// 1. 基本门（AND）garble→evaluate 真值表对拍（4 组输入）；
// 2. 基本门（XOR）garble→evaluate 真值表对拍（4 组输入，Free-XOR 零通信）；
// 3. d-bit 比较电路对拍明文（100 随机对，d=8/16/64）；
// 4. Millionaires' compare_joint 对拍（a<b 明文，边界 case）。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "crypto/garble/half_gate.h"
#include "crypto/garble/millionaire.h"
#include "crypto/prg/prg.h"
#include "utils/result.h"

using namespace sharea;
using namespace sharea::crypto::garble;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                                \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "garble_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                  \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x47, 0x41, 0x52, 0x42, 0x54, 0x45, 0x53, 0x54,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// ---- 1. AND 门真值表对拍 ----
void test_and_gate_truth_table() {
  auto prg = make_test_prg(1);
  // 构造单 AND 门：线 0 = a, 线 1 = b, 线 2 = out。
  std::vector<GateDesc> gates = {{GateType::kAnd, 0, 1, 2}};
  const std::uint32_t out_wire = 2;
  const std::uint32_t num_wires = 3;
  const std::size_t num_inputs = 2;

  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      GarbledCircuit gc;
      Garbler garbler;
      Status st = garbler.garble(gates, out_wire, num_wires, num_inputs, prg, &gc);
      CHECK(st.is_ok());
      if (st.is_err()) {
        return;
      }
      // input bits（全线：a, b）。
      std::uint8_t bits[2] = {static_cast<std::uint8_t>(a),
                              static_cast<std::uint8_t>(b)};
      SecretVec active;
      st = garbler.encode(gc, bits, &active);
      CHECK(st.is_ok());
      Evaluator evaluator;
      SecretVec out_label;
      st = evaluator.eval(gc, active, &out_label);
      CHECK(st.is_ok());
      const std::uint8_t result = Evaluator::decode_bit(out_label.data());
      const std::uint8_t expected = static_cast<std::uint8_t>(a & b);
      if (result != expected) {
        std::fprintf(stderr,
                     "garble_test: AND mismatch a=%d b=%d result=%d expected=%d\n",
                     a, b, result, expected);
      }
      CHECK(result == expected);
    }
  }
}

// ---- 2. XOR 门真值表对拍（Free-XOR 零通信）----
void test_xor_gate_truth_table() {
  auto prg = make_test_prg(2);
  std::vector<GateDesc> gates = {{GateType::kXor, 0, 1, 2}};
  const std::uint32_t out_wire = 2;
  const std::uint32_t num_wires = 3;
  const std::size_t num_inputs = 2;

  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      GarbledCircuit gc;
      Garbler garbler;
      Status st = garbler.garble(gates, out_wire, num_wires, num_inputs, prg, &gc);
      CHECK(st.is_ok());
      if (st.is_err()) {
        return;
      }
      std::uint8_t bits[2] = {static_cast<std::uint8_t>(a),
                              static_cast<std::uint8_t>(b)};
      SecretVec active;
      st = garbler.encode(gc, bits, &active);
      CHECK(st.is_ok());
      Evaluator evaluator;
      SecretVec out_label;
      st = evaluator.eval(gc, active, &out_label);
      CHECK(st.is_ok());
      const std::uint8_t result = Evaluator::decode_bit(out_label.data());
      const std::uint8_t expected = static_cast<std::uint8_t>(a ^ b);
      if (result != expected) {
        std::fprintf(stderr,
                     "garble_test: XOR mismatch a=%d b=%d result=%d expected=%d\n",
                     a, b, result, expected);
      }
      CHECK(result == expected);
    }
  }
}

// ---- 3. d-bit 比较电路对拍明文（100 随机对，d=8/16/64）----
void test_compare_circuit_d(std::size_t d) {
  auto prg = make_test_prg(static_cast<unsigned>(d));
  std::uint64_t buf[2];
  for (int iter = 0; iter < 100; ++iter) {
    prg.fill(buf, 2);
    // 截断到 d 位。
    const std::uint64_t mask = (d >= 64) ? ~0ULL : ((std::uint64_t(1) << d) - 1);
    const std::uint64_t a = buf[0] & mask;
    const std::uint64_t b = buf[1] & mask;
    const std::uint8_t expected = (a < b) ? 1 : 0;

    std::uint8_t result;
    Status st = compare_joint(a, b, d, prg, &result);
    CHECK(st.is_ok());
    if (st.is_err()) {
      return;
    }
    if (result != expected) {
      std::fprintf(stderr,
                   "garble_test: compare d=%zu mismatch a=%llu b=%llu "
                   "result=%d expected=%d\n",
                   d, (unsigned long long)a, (unsigned long long)b, result, expected);
    }
    CHECK(result == expected);
  }
}

// ---- 4. Millionaires' 边界 case ----
void test_compare_boundary() {
  auto prg = make_test_prg(3);
  // 边界：a=b, a=0, b=0, a=b-1, a=b+1, 全 0, 全 1。
  struct Case {
    std::uint64_t a;
    std::uint64_t b;
    std::size_t d;
    std::uint8_t expected;
  };
  const Case cases[] = {
      {0, 0, 8, 0},          // a=b
      {0, 1, 8, 1},          // a<b
      {1, 0, 8, 0},          // a>b
      {255, 0, 8, 0},        // a max, b=0
      {0, 255, 8, 1},        // a=0, b max
      {254, 255, 8, 1},      // a=b-1
      {255, 254, 8, 0},      // a=b+1
      {0, 0, 16, 0},         // d=16 边界
      {65535, 0, 16, 0},
      {0, 65535, 16, 1},
      {0, 0, 64, 0},         // d=64 边界
      {1, 0, 64, 0},
      {0, 1, 64, 1},
      {0xFFFFFFFFFFFFFFFFULL, 0, 64, 0},
      {0, 0xFFFFFFFFFFFFFFFFULL, 64, 1},
      {0x8000000000000000ULL, 0, 64, 0},  // MSB test
      {0, 0x8000000000000000ULL, 64, 1},
  };

  for (const auto& c : cases) {
    std::uint8_t result;
    Status st = compare_joint(c.a, c.b, c.d, prg, &result);
    CHECK(st.is_ok());
    if (st.is_err()) {
      return;
    }
    if (result != c.expected) {
      std::fprintf(stderr,
                   "garble_test: boundary mismatch a=%llu b=%llu d=%zu "
                   "result=%d expected=%d\n",
                   (unsigned long long)c.a, (unsigned long long)c.b, c.d,
                   result, c.expected);
    }
    CHECK(result == c.expected);
  }
}

}  // namespace

int main() {
  test_and_gate_truth_table();
  test_xor_gate_truth_table();
  test_compare_circuit_d(8);
  test_compare_circuit_d(16);
  test_compare_circuit_d(64);
  test_compare_boundary();

  if (g_failures > 0) {
    std::fprintf(stderr, "garble_test: %d FAILURES\n", g_failures);
    return 1;
  }
  std::printf("garble_test: PASS\n");
  return 0;
}
