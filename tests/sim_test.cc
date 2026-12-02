// tests/sim_test.cc —— sim 仿真器 fc 链端到端测试（development-plan.md §6.1-8；
// coding-standard.md §8 验证三层门第二层"协议仿真"）
//
// 覆盖（任务书：examples 核心逻辑的测试化副本——examples/mnist_lenet 的
// 降级独立可执行不进 ctest，本测试把同一条 fc 链进回归）：
// 1. dealer 物料扩充：dealer_put_trunc（受限域 ρ 均匀采样）——sim.h 6.1-8 新增；
// 2. fc 链端到端（§4.4 第二层）：h1 = ReLU(trunc(x·W1)+b1) → h2 = ReLU(trunc(h1·W2)+b2)
//    → logits = trunc(h2·W3)+b3（LeNet fc 子链 400→120→84→10 的缩小版：
//    测试用 64→32→16→8——结构同、维度缩小保测试时延）——两方 SimPair 仿真，
//    reveal 对拍 C++ 内明文 int64 oracle；
// 3. trunc 精度（受限域 ρ 均匀采样的 headroom 域精确性——与 share_test 的
//    ρ=0 对拍互补：本链用 dealer 均匀 ρ）。
//
// 定点域设计：|x| ≤ 2^15、|W| ≤ 2^13、|b| ≤ 2^11——链 int64 中间积 < 2^40，
// headroom 域内无环绕，exact-match。
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "ops/matmul/matmul.h"
#include "ops/relu/relu.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/truncation.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现链接锚（ops_test.cc 同模式）。
#include "ops/backends/fss/relu_fss.h"
#include "ops/backends/ot/matmul_ot.h"

using namespace sharea;
using sharea::ops::SecureMatMul;
using sharea::ops::SecureReLU;
using sharea::test::sim::SimPair;

namespace {

// ---- 静态库 TU 拉入锚（ops_test.cc 同模式：注册表自注册对象所在 TU 无引用
// 符号会被链接器丢弃——注册表空，NCS 实测踩中）----
[[maybe_unused]] const volatile bool scl_tu_anchor_matmul_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_relu_fss = [] {
  sharea::ops::backends::ReluFssBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                                \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "sim_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                  \
  } while (0)

// 测试 PRG（固定种子；域 "SIMT"）。
sharea::crypto::prg::Prg make_test_prg() {
  const std::uint8_t seed[16] = {0x53, 0x49, 0x4D, 0x54, 0x53, 0x49, 0x4D, 0x54,
                                 0x21, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01};
  return sharea::crypto::prg::Prg(seed).derive_child(0x51B1, 0);
}

// 明文 fc 层 oracle（int64；域设计无环绕）。
std::vector<std::int64_t> plain_fc(const std::vector<std::int64_t>& x,
                                   const std::vector<std::int64_t>& w,
                                   const std::vector<std::int64_t>& b, std::uint32_t m,
                                   std::uint32_t k, std::uint32_t n, bool relu,
                                   unsigned s) {
  std::vector<std::int64_t> y(static_cast<std::size_t>(m) * n);
  for (std::uint32_t i = 0; i < m; ++i) {
    for (std::uint32_t j = 0; j < n; ++j) {
      std::int64_t acc = 0;
      for (std::uint32_t t = 0; t < k; ++t) {
        acc += x[static_cast<std::size_t>(i) * k + t] *
               w[static_cast<std::size_t>(t) * n + j];
      }
      const std::int64_t v = (acc >> s) + b[j];
      y[static_cast<std::size_t>(i) * n + j] = relu ? (v > 0 ? v : 0) : v;
    }
  }
  return y;
}

// ---- 1. dealer_put_trunc 物料契约：两份之和 = 受限域 ρ（非平凡 mask 拆分）----
void test_dealer_trunc_material() {
  constexpr unsigned s = 14;
  constexpr std::size_t n = 128;
  SimPair sim(s);
  sim.dealer_put_trunc(1, n, s);

  const sharea::MaterialTypeId mt = sharea::share::trunc_material_type(s);
  sharea::Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(n);
  sh.ndim = 1;
  auto h0 = sim.mat0().acquire(mt, sh);
  auto h1 = sim.mat1().acquire(mt, sh);
  CHECK(h0.is_ok());
  CHECK(h1.is_ok());
  if (h0.is_ok() && h1.is_ok()) {
    const std::int64_t range = std::int64_t(1) << (62 - s);
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环加法（份额重构），有意环绕。
      const std::uint64_t rho_u = h0.value().data[i] + h1.value().data[i];
      const std::int64_t rho = static_cast<std::int64_t>(rho_u);
      // 受限域 [-2^(62-s), 2^(62-s))（truncation.h 物料契约）。
      CHECK(rho >= -range);
      CHECK(rho < range);
    }
  }
}

// ---- 2. fc 链端到端（两方 SimPair 仿真 vs 明文 oracle，exact-match）----
void test_fc_chain_e2e() {
  // 缩小版 fc 链：64→32→16→8（LeNet fc 子链 400→120→84→10 的结构同型缩小）。
  constexpr std::uint32_t kBatch = 4;
  constexpr std::uint32_t kIn1 = 64, kOut1 = 32, kOut2 = 16, kOut3 = 8;
  constexpr unsigned s = 14;
  auto prg = make_test_prg();

  // 数据（定点域设计：15/13/11-bit 幅值——链积 < 2^40，headroom 域内）。
  std::vector<std::int64_t> x(static_cast<std::size_t>(kBatch) * kIn1);
  std::vector<std::int64_t> w1(static_cast<std::size_t>(kIn1) * kOut1),
      b1(kOut1), w2(static_cast<std::size_t>(kOut1) * kOut2), b2(kOut2),
      w3(static_cast<std::size_t>(kOut2) * kOut3), b3(kOut3);
  std::vector<std::uint64_t> words(256);
  const auto fill = [&](std::vector<std::int64_t>* v, unsigned mag_shift) {
    prg.fill(words.data(), words.size());
    for (std::size_t i = 0; i < v->size(); ++i) {
      const std::uint64_t mag = words[i % words.size()] >> mag_shift;
      (*v)[i] = ((words[i % words.size()] & 1) != 0)
                    ? -static_cast<std::int64_t>(mag)
                    : static_cast<std::int64_t>(mag);
    }
  };
  fill(&x, 49);    // 15-bit
  fill(&w1, 51);   // 13-bit
  fill(&w2, 51);
  fill(&w3, 51);
  fill(&b1, 53);   // 11-bit
  fill(&b2, 53);
  fill(&b3, 53);

  // 明文 oracle 链。
  const auto h1_p = plain_fc(x, w1, b1, kBatch, kIn1, kOut1, true, s);
  const auto h2_p = plain_fc(h1_p, w2, b2, kBatch, kOut1, kOut2, true, s);
  const auto logits_p = plain_fc(h2_p, w3, b3, kBatch, kOut2, kOut3, false, s);

  // 环表示 + 份额 mask。
  const auto to_u = [](const std::vector<std::int64_t>& v) {
    std::vector<std::uint64_t> u(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      u[i] = static_cast<std::uint64_t>(v[i]);
    }
    return u;
  };
  std::vector<std::uint64_t> x_u = to_u(x), w1_u = to_u(w1), w2_u = to_u(w2),
                             w3_u = to_u(w3);
  std::vector<std::uint64_t> x_mask(x_u.size()), w1_m(w1_u.size()), w2_m(w2_u.size()),
      w3_m(w3_u.size());
  prg.fill(x_mask.data(), x_mask.size());
  prg.fill(w1_m.data(), w1_m.size());
  prg.fill(w2_m.data(), w2_m.size());
  prg.fill(w3_m.data(), w3_m.size());

  // SimPair + 物料（每层 triple/trunc/relu；batch*kOut 元素）。
  SimPair sim(s);
  sim.dealer_put_triple_matmul(1, kBatch, kIn1, kOut1);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kBatch) * kOut1, s);
  sim.dealer_put_relu(1, static_cast<std::size_t>(kBatch) * kOut1);
  sim.dealer_put_triple_matmul(1, kBatch, kOut1, kOut2);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kBatch) * kOut2, s);
  sim.dealer_put_relu(1, static_cast<std::size_t>(kBatch) * kOut2);
  sim.dealer_put_triple_matmul(1, kBatch, kOut2, kOut3);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kBatch) * kOut3, s);

  // 单 fc 层协议步（一方视角；err 透传手动解包——ops_test 链 lambda 同模式；
  // k_in 经 mm 的绑定 shape 进入协议（本函数不直接消费）——形参省略）。
  auto fc_one_layer = [&](PartyCtx& ctx, std::uint32_t n_out,
                           const std::vector<std::uint64_t>& w_u,
                           const std::vector<std::uint64_t>& w_mask,
                           const std::vector<std::int64_t>& bias, bool with_relu,
                           sharea::AdditiveShareZ64Plain&& cur, SecureMatMul& mm,
                           SecureReLU* relu) -> sharea::Result<sharea::AdditiveShareZ64Plain> {
    auto w_s = sharea::split_secret<Z64, Plain>(w_u.data(), w_mask.data(), w_u.size());
    // 本方 W 份额选择：party_id 0 = first、1 = second（双方各持各的份额）。
    sharea::AdditiveShareZ64Plain w_half =
        ctx.party_id() == 0 ? std::move(w_s.first) : std::move(w_s.second);
    std::vector<sharea::InputArg> args;
    args.push_back(sharea::InputArg::from_share(sharea::Share(std::move(cur))));
    args.push_back(sharea::InputArg::from_share(sharea::Share(std::move(w_half))));
    auto prod = mm.online(ctx, std::move(args));
    if (prod.is_err()) {
      return sharea::Result<sharea::AdditiveShareZ64Plain>::err(prod.error());
    }
    auto prod_share = prod.value()[0].as_z64_plain();
    if (prod_share.is_err()) {
      return sharea::Result<sharea::AdditiveShareZ64Plain>::err(prod_share.error());
    }
    auto trunced =
        sharea::share::trunc_share(prod_share.value(), s, ctx.party(), ctx.pool());
    if (trunced.is_err()) {
      return sharea::Result<sharea::AdditiveShareZ64Plain>::err(trunced.error());
    }
    // bias 并入（P0 + b、P1 + 0：加法份额化）。
    if (ctx.party_id() == 0) {
      sharea::SecretVec payload(trunced.value().size());
      for (std::size_t i = 0; i < payload.size(); ++i) {
        // SCL_WRAPAROUND: 环加法（bias 并入），有意环绕。
        payload[i] = trunced.value()[i];
      }
      for (std::uint32_t r = 0; r < kBatch; ++r) {
        for (std::uint32_t j = 0; j < n_out; ++j) {
          payload[static_cast<std::size_t>(r) * n_out + j] +=
              static_cast<std::uint64_t>(bias[j]);
        }
      }
      trunced.value().rebind(std::move(payload));
    }
    if (!with_relu) {
      return sharea::Result<sharea::AdditiveShareZ64Plain>::ok(std::move(trunced.value()));
    }
    std::vector<sharea::InputArg> rargs;
    rargs.push_back(
        sharea::InputArg::from_share(sharea::Share(std::move(trunced.value()))));
    auto relu_out = relu->online(ctx, std::move(rargs));
    if (relu_out.is_err()) {
      return sharea::Result<sharea::AdditiveShareZ64Plain>::err(relu_out.error());
    }
    auto out_share = relu_out.value()[0].as_z64_plain();
    if (out_share.is_err()) {
      return sharea::Result<sharea::AdditiveShareZ64Plain>::err(out_share.error());
    }
    return sharea::Result<sharea::AdditiveShareZ64Plain>::ok(std::move(out_share.value()));
  };

  auto x_s = sharea::split_secret<Z64, Plain>(x_u.data(), x_mask.data(), x_u.size());

  std::vector<Share> logits0, logits1;
  auto chain = [&](PartyCtx& ctx,
                   sharea::AdditiveShareZ64Plain x_half) -> sharea::Result<std::vector<Share>> {
    SecureMatMul mm1({kBatch, kIn1, kOut1}, "ot");
    SecureReLU relu1(kBatch * kOut1, "fss");
    SecureMatMul mm2({kBatch, kOut1, kOut2}, "ot");
    SecureReLU relu2(kBatch * kOut2, "fss");
    SecureMatMul mm3({kBatch, kOut2, kOut3}, "ot");
    if (mm1.meta() == nullptr || mm2.meta() == nullptr || mm3.meta() == nullptr ||
        relu1.meta() == nullptr || relu2.meta() == nullptr) {
      return sharea::Result<std::vector<Share>>::err(
          {sharea::SclErrorCode::kInternal, "sim_test: backend not bound"});
    }
    auto h1 = fc_one_layer(ctx, kOut1, w1_u, w1_m, b1, true, std::move(x_half),
                           mm1, &relu1);
    if (h1.is_err()) {
      return sharea::Result<std::vector<Share>>::err(h1.error());
    }
    auto h2 = fc_one_layer(ctx, kOut2, w2_u, w2_m, b2, true,
                           std::move(h1.value()), mm2, &relu2);
    if (h2.is_err()) {
      return sharea::Result<std::vector<Share>>::err(h2.error());
    }
    SecureReLU unused(1, "fss");  // 末层无 ReLU（with_relu=false 不消费）
    auto h3 = fc_one_layer(ctx, kOut3, w3_u, w3_m, b3, false,
                           std::move(h2.value()), mm3, &unused);
    if (h3.is_err()) {
      return sharea::Result<std::vector<Share>>::err(h3.error());
    }
    std::vector<Share> out;
    out.push_back(sharea::Share(std::move(h3.value())));
    return sharea::Result<std::vector<Share>>::ok(std::move(out));
  };
  sharea::test::sim::run_pair_collect(
      &logits0, &logits1, sim.ctx0(), sim.ctx1(),
      [&](PartyCtx& ctx) { return chain(ctx, std::move(x_s.first)); },
      [&](PartyCtx& ctx) { return chain(ctx, std::move(x_s.second)); });

  CHECK(!logits0.empty() && !logits1.empty());
  const std::size_t total = static_cast<std::size_t>(kBatch) * kOut3;
  CHECK(logits0[0].size() == total);
  std::uint32_t match = 0;
  for (std::uint32_t r = 0; r < kBatch; ++r) {
    std::uint32_t pred_proto = 0, pred_plain = 0;
    for (std::uint32_t j = 0; j < kOut3; ++j) {
      const std::size_t idx = static_cast<std::size_t>(r) * kOut3 + j;
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::int64_t got =
          static_cast<std::int64_t>(logits0[0][idx] + logits1[0][idx]);
      CHECK(got == logits_p[idx]);  // exact-match（域设计内无环绕+精确截断）
      if (got >
          static_cast<std::int64_t>(logits0[0][static_cast<std::size_t>(r) * kOut3 +
                                             pred_proto] +
                                    logits1[0][static_cast<std::size_t>(r) * kOut3 +
                                              pred_proto])) {
        pred_proto = j;
      }
      if (logits_p[idx] > logits_p[static_cast<std::size_t>(r) * kOut3 + pred_plain]) {
        pred_plain = j;
      }
    }
    if (pred_proto == pred_plain) {
      ++match;
    }
  }
  CHECK(match == kBatch);
}

}  // namespace

int main() {
  test_dealer_trunc_material();
  test_fc_chain_e2e();
  if (g_failures == 0) {
    std::printf("sim_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("sim_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
