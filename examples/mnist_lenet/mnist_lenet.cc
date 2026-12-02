// examples/mnist_lenet/mnist_lenet.cc —— MNIST LeNet 端到端示例（M1 fc 子链版）
// （development-plan.md §6.1-8、§4.1 M1 LeNet/MNIST）
//
// ============ 降级声明（如实，PROGRESS 债务登记） ============
// 1. 数据降级：NCS 无 MNIST 且外网封锁——本示例用 gen_data.py 固定种子合成的
//    伪随机图像 + 伪随机权重（lennet_fc_data.bin）。合成数据下"预测一致率"
//    检验的是**两方仿真 vs 明文计算的数值一致性**（对拍语义），非分类准确率。
//    MNIST 真数据后续补（数据文件格式已兼容——同格式 MNIST 导出文件放入即
//    加载，C++ 侧无需改）。
// 2. 网络降级：LeNet 的 **fc 子链**（400→120→84→10 + ReLU）——M1 算子集只有
//    matmul/relu/trunc；conv/pool 是 M2（§6.3-4 im2col），接入后换全网络。
//    LeNet 层次按标准 LeNet fc 维度（任务书 shape 链）；legacy/training/
//    models/Lenet.py 的 fc 是 800→500→10 变体——差异记录于任务报告。
//
// 协议链（每 fc 层）：matmul("ot") → trunc(s) → bias 并入（加法份额化：P0 加
// bias_int、P1 加 0——公开常量无交互并入）→ ReLU("fss")（末层无 ReLU——logits）。
//
// 定点域设计（headroom 论证）：|x_int| ≤ 2^15、|W_int| ≤ ~2^13、|b_int| ≤ 2^11，
// 三层链 int64 中间积 < 2^45——远小于 2^62 headroom 域，明文 oracle（int64）
// 与协议（环运算 + 精确截断）均无环绕，exact-match 对拍成立。
//
// 输出（§4.8：只含公开元数据——shape/时延/一致率；无秘密）。
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "ops/matmul/matmul.h"
#include "ops/relu/relu.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/truncation.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现链接锚（ops_test.cc 同模式：静态库自注册 TU 拉入）。
#include "ops/backends/fss/relu_fss.h"
#include "ops/backends/ot/matmul_ot.h"

using namespace sharea;
using sharea::ops::SecureMatMul;
using sharea::ops::SecureReLU;
using sharea::test::sim::SimPair;

namespace {

[[maybe_unused]] const volatile bool scl_tu_anchor_matmul_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_relu_fss = [] {
  sharea::ops::backends::ReluFssBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

// fc 子链维度（标准 LeNet fc）。
constexpr std::uint32_t kFlat = 400;
constexpr std::uint32_t kFc1Out = 120;
constexpr std::uint32_t kFc2Out = 84;
constexpr std::uint32_t kFc3Out = 10;
constexpr unsigned kScale = 14;
constexpr std::uint32_t kBatch = 10;  // 前 10 张对拍打印（任务书验收口径）

// ---- 数据文件（gen_data.py 镜像格式；同格式 MNIST 导出兼容）----
struct FcData {
  std::vector<std::int64_t> images;                   // num_images * 400（定点）
  std::vector<std::int64_t> w1, b1, w2, b2, w3, b3;  // 定点权重/偏置
  std::uint32_t num_images = 0;
};

bool load_fc_data(const char* path, FcData* out) {
  FILE* f = std::fopen(path, "rb");
  if (f == nullptr) {
    return false;
  }
  unsigned char magic[4];
  std::uint32_t num_images = 0, num_classes = 0;
  if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "SCLD", 4) != 0 ||
      std::fread(&num_images, 4, 1, f) != 1 ||
      std::fread(&num_classes, 4, 1, f) != 1 || num_images == 0) {
    std::fclose(f);
    return false;
  }
  (void)num_classes;  // 格式字段（=10；加载侧不分支）
  const auto read_i64 = [&](std::size_t n, std::vector<std::int64_t>* v) {
    v->resize(n);
    return std::fread(v->data(), 8, n, f) == n;
  };
  const bool ok =
      read_i64(static_cast<std::size_t>(num_images) * kFlat, &out->images) &&
      read_i64(static_cast<std::size_t>(kFlat) * kFc1Out, &out->w1) &&
      read_i64(kFc1Out, &out->b1) &&
      read_i64(static_cast<std::size_t>(kFc1Out) * kFc2Out, &out->w2) &&
      read_i64(kFc2Out, &out->b2) &&
      read_i64(static_cast<std::size_t>(kFc2Out) * kFc3Out, &out->w3) &&
      read_i64(kFc3Out, &out->b3);
  std::fclose(f);
  if (!ok) {
    return false;
  }
  out->num_images = num_images;
  return true;
}

// ---- 明文 oracle（int64 定点链；域论证见头注——无环绕）----
std::vector<std::int64_t> plain_fc(const std::vector<std::int64_t>& x,
                                   const std::vector<std::int64_t>& w,
                                   const std::vector<std::int64_t>& b,
                                   std::uint32_t m, std::uint32_t k, std::uint32_t n,
                                   bool relu) {
  std::vector<std::int64_t> y(static_cast<std::size_t>(m) * n);
  for (std::uint32_t i = 0; i < m; ++i) {
    for (std::uint32_t j = 0; j < n; ++j) {
      std::int64_t acc = 0;
      for (std::uint32_t t = 0; t < k; ++t) {
        acc += x[static_cast<std::size_t>(i) * k + t] *
               w[static_cast<std::size_t>(t) * n + j];
      }
      const std::int64_t v = (acc >> kScale) + b[j];  // 截断 + bias
      y[static_cast<std::size_t>(i) * n + j] = relu ? (v > 0 ? v : 0) : v;
    }
  }
  return y;
}

// ---- 单 fc 层协议步（一方视角）：cur → matmul → trunc → bias → [ReLU] ----
// 返回下一层输入份额（batch*n_out 定点域）。err 全程透传（手动解包——
// SCL_TRY 在被多次调用的 helper 内展开同名变量的重定义风险，逐层展开）。
Result<AdditiveShareZ64Plain> fc_one_layer(
    PartyCtx& ctx, std::uint32_t k_in, std::uint32_t n_out,
    const std::vector<std::uint64_t>& w_u, const std::vector<std::uint64_t>& w_mask,
    const std::vector<std::int64_t>& bias, bool with_relu,
    AdditiveShareZ64Plain&& cur, SecureMatMul& mm, SecureReLU* relu) {
  // W 份额拆分（mask 公开——(x+mask, −mask) 对中单独知 mask 不构成 reveal；
  // 本方半选择：party_id 0 = first、1 = second——双方各持各的份额）。
  auto w_s = sharea::split_secret<Z64, Plain>(w_u.data(), w_mask.data(),
                                           static_cast<std::size_t>(k_in) * n_out);
  AdditiveShareZ64Plain w_half =
      ctx.party_id() == 0 ? std::move(w_s.first) : std::move(w_s.second);

  // 1) matmul（Beaver：环积 = 原始积，含 2^(2s) 增幅——由 trunc 收回）。
  std::vector<sharea::InputArg> args;
  args.push_back(sharea::InputArg::from_share(sharea::Share(std::move(cur))));
  args.push_back(sharea::InputArg::from_share(sharea::Share(std::move(w_half))));
  auto prod = mm.online(ctx, std::move(args));
  if (prod.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(prod.error());
  }
  auto prod_share = prod.value()[0].as_z64_plain();
  if (prod_share.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(prod_share.error());
  }

  // 2) trunc（>>s：受限域 ρ 物料在 headroom 域内精确）。
  auto trunced =
      sharea::share::trunc_share(prod_share.value(), kScale, ctx.party(), ctx.pool());
  if (trunced.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(trunced.error());
  }

  // 3) bias 并入（加法份额化：P0 + bias、P1 + 0——公开常量，无交互）。
  if (ctx.party_id() == 0) {
    std::vector<std::uint64_t> bias_share(n_out);
    for (std::uint32_t j = 0; j < n_out; ++j) {
      // SCL_WRAPAROUND: 环加法（份额并入），有意环绕。
      bias_share[j] = static_cast<std::uint64_t>(bias[j]);
    }
    // 逐元素 +=（AdditiveShare 无逐元素公开值入口——经 reveal 域内直接构造：
    // 本方份额 + bias 构成新份额对的一半，P1 侧保持原份额——两份之和恰含
    // bias，加法份额化语义正确）。
    std::vector<std::uint64_t> cur_vals(trunced.value().size());
    for (std::size_t i = 0; i < cur_vals.size(); ++i) {
      cur_vals[i] = trunced.value()[i];
    }
    for (std::uint32_t r = 0; r < kBatch; ++r) {
      for (std::uint32_t j = 0; j < n_out; ++j) {
        // SCL_WRAPAROUND: 环加法（bias 并入），有意环绕。
        cur_vals[static_cast<std::size_t>(r) * n_out + j] += bias_share[j];
      }
    }
    sharea::SecretVec payload(cur_vals.begin(), cur_vals.end());
    trunced.value().rebind(std::move(payload));
  }

  // 4) ReLU（末层跳过——logits 输出）。
  if (!with_relu) {
    return Result<AdditiveShareZ64Plain>::ok(std::move(trunced.value()));
  }
  std::vector<sharea::InputArg> rargs;
  rargs.push_back(
      sharea::InputArg::from_share(sharea::Share(std::move(trunced.value()))));
  auto relu_out = relu->online(ctx, std::move(rargs));
  if (relu_out.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(relu_out.error());
  }
  auto out_share = relu_out.value()[0].as_z64_plain();
  if (out_share.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(out_share.error());
  }
  return Result<AdditiveShareZ64Plain>::ok(std::move(out_share.value()));
}

}  // namespace

int main(int argc, char** argv) {
  // 数据文件：argv[1] 或脚本同目录默认名（gen_data.py 产物）。
  std::string data_path = (argc > 1) ? argv[1] : "lennet_fc_data.bin";
  FcData data;
  if (!load_fc_data(data_path.c_str(), &data)) {
    std::fprintf(stderr,
                 "mnist_lenet: cannot load data file '%s'\n"
                 "  run: python3 examples/mnist_lenet/gen_data.py\n",
                 data_path.c_str());
    return 1;
  }
  if (data.num_images < kBatch) {
    std::fprintf(stderr, "mnist_lenet: need >= %u images (got %u)\n", kBatch,
                 data.num_images);
    return 1;
  }

  // ---- 前 kBatch 张：x 定点 → 环表示 + 固定 mask 拆分 ----
  std::vector<std::uint64_t> x_u(static_cast<std::size_t>(kBatch) * kFlat);
  std::vector<std::uint64_t> x_mask(x_u.size());
  for (std::size_t i = 0; i < x_u.size(); ++i) {
    x_u[i] = static_cast<std::uint64_t>(data.images[i]);
    x_mask[i] = 0x9E3779B97F4A7C15ULL * (i + 1);
  }
  auto x_s = sharea::split_secret<Z64, Plain>(x_u.data(), x_mask.data(), x_u.size());

  // ---- SimPair + 物料预备（每层 triple/trunc/relu ×1；batch=10 共 3 层）----
  SimPair sim(kScale);
  sim.dealer_put_triple_matmul(1, kBatch, kFlat, kFc1Out);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kBatch) * kFc1Out, kScale);
  sim.dealer_put_relu(1, static_cast<std::size_t>(kBatch) * kFc1Out);
  sim.dealer_put_triple_matmul(1, kBatch, kFc1Out, kFc2Out);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kBatch) * kFc2Out, kScale);
  sim.dealer_put_relu(1, static_cast<std::size_t>(kBatch) * kFc2Out);
  sim.dealer_put_triple_matmul(1, kBatch, kFc2Out, kFc3Out);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kBatch) * kFc3Out, kScale);

  // 明文权重 → 环表示（W 份额拆分 mask：固定）。
  const auto to_u = [](const std::vector<std::int64_t>& v) {
    std::vector<std::uint64_t> u(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      u[i] = static_cast<std::uint64_t>(v[i]);
    }
    return u;
  };
  std::vector<std::uint64_t> w1_u = to_u(data.w1), w2_u = to_u(data.w2),
                             w3_u = to_u(data.w3);
  std::vector<std::uint64_t> w1_mask(w1_u.size()), w2_mask(w2_u.size()),
      w3_mask(w3_u.size());
  for (std::size_t i = 0; i < w1_mask.size(); ++i) {
    w1_mask[i] = 0xD1B54A32D192ED03ULL * (i + 1);
  }
  for (std::size_t i = 0; i < w2_mask.size(); ++i) {
    w2_mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  for (std::size_t i = 0; i < w3_mask.size(); ++i) {
    w3_mask[i] = 0x9E3779B97F4A7C15ULL * (i + 5);
  }

  // ---- 双方链执行（run_pair_collect；链体见 fc_one_layer 注记）----
  std::vector<Share> logits0, logits1;
  auto t_start = std::chrono::steady_clock::now();
  auto chain = [&](PartyCtx& ctx,
                   AdditiveShareZ64Plain x_half) -> Result<std::vector<Share>> {
    SecureMatMul mm1({kBatch, kFlat, kFc1Out}, "ot");
    SecureReLU relu1(kBatch * kFc1Out, "fss");
    SecureMatMul mm2({kBatch, kFc1Out, kFc2Out}, "ot");
    SecureReLU relu2(kBatch * kFc2Out, "fss");
    SecureMatMul mm3({kBatch, kFc2Out, kFc3Out}, "ot");
    if (mm1.meta() == nullptr || mm2.meta() == nullptr || mm3.meta() == nullptr) {
      return Result<std::vector<Share>>::err(
          {sharea::SclErrorCode::kUnsupported, "mnist_lenet: backend not bound"});
    }
    if (mm1.offline(ctx).is_err() || mm2.offline(ctx).is_err() ||
        mm3.offline(ctx).is_err()) {
      return Result<std::vector<Share>>::err(
          {sharea::SclErrorCode::kInternal, "mnist_lenet: offline failed"});
    }

    auto h1 = fc_one_layer(ctx, kFlat, kFc1Out, w1_u, w1_mask, data.b1,
                           /*with_relu=*/true, std::move(x_half), mm1, &relu1);
    if (h1.is_err()) {
      return Result<std::vector<Share>>::err(h1.error());
    }
    auto h2 = fc_one_layer(ctx, kFc1Out, kFc2Out, w2_u, w2_mask, data.b2,
                           /*with_relu=*/true, std::move(h1.value()), mm2, &relu2);
    if (h2.is_err()) {
      return Result<std::vector<Share>>::err(h2.error());
    }
    SecureReLU dummy_relu(1, "fss");  // 末层无 ReLU；fc_one_layer 的 with_relu=false 不消费
    auto h3 = fc_one_layer(ctx, kFc2Out, kFc3Out, w3_u, w3_mask, data.b3,
                           /*with_relu=*/false, std::move(h2.value()), mm3, &dummy_relu);
    if (h3.is_err()) {
      return Result<std::vector<Share>>::err(h3.error());
    }
    std::vector<Share> out;
    out.push_back(sharea::Share(std::move(h3.value())));
    return Result<std::vector<Share>>::ok(std::move(out));
  };
  sharea::test::sim::run_pair_collect(
      &logits0, &logits1, sim.ctx0(), sim.ctx1(),
      [&](PartyCtx& ctx) { return chain(ctx, std::move(x_s.first)); },
      [&](PartyCtx& ctx) { return chain(ctx, std::move(x_s.second)); });
  const auto t_end = std::chrono::steady_clock::now();
  const std::uint64_t e2e_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());

  if (logits0.empty() || logits1.empty()) {
    std::fprintf(stderr, "mnist_lenet: FAIL: no logits\n");
    return 1;
  }

  // ---- 对拍：协议 reveal vs 明文 oracle（argmax 逐张比对）----
  std::vector<std::int64_t> x_plain(x_u.size());
  for (std::size_t i = 0; i < x_u.size(); ++i) {
    x_plain[i] = data.images[i];
  }
  const auto h1_p = plain_fc(x_plain, data.w1, data.b1, kBatch, kFlat, kFc1Out, true);
  const auto h2_p = plain_fc(h1_p, data.w2, data.b2, kBatch, kFc1Out, kFc2Out, true);
  const auto logits_p =
      plain_fc(h2_p, data.w3, data.b3, kBatch, kFc2Out, kFc3Out, false);

  std::uint32_t match = 0;
  std::uint64_t max_abs_err = 0;
  for (std::uint32_t r = 0; r < kBatch; ++r) {
    std::uint32_t pred_proto = 0, pred_plain = 0;
    for (std::uint32_t j = 0; j < kFc3Out; ++j) {
      const std::size_t idx = static_cast<std::size_t>(r) * kFc3Out + j;
      // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
      const std::uint64_t got = logits0[0][idx] + logits1[0][idx];
      const std::int64_t got_signed = static_cast<std::int64_t>(got);
      const std::int64_t diff = got_signed > logits_p[idx]
                                    ? got_signed - logits_p[idx]
                                    : logits_p[idx] - got_signed;
      if (static_cast<std::uint64_t>(diff) > max_abs_err) {
        max_abs_err = static_cast<std::uint64_t>(diff);
      }
      if (got_signed > static_cast<std::int64_t>(
                           logits0[0][static_cast<std::size_t>(r) * kFc3Out + pred_proto] +
                           logits1[0][static_cast<std::size_t>(r) * kFc3Out + pred_proto])) {
        pred_proto = j;
      }
      if (logits_p[idx] > logits_p[static_cast<std::size_t>(r) * kFc3Out + pred_plain]) {
        pred_plain = j;
      }
    }
    const bool ok = (pred_proto == pred_plain);
    if (ok) {
      ++match;
    }
    std::printf("mnist_lenet: image %u: protocol=%u plaintext=%u %s\n", r,
                pred_proto, pred_plain, ok ? "MATCH" : "MISMATCH");
  }

  const double rate = static_cast<double>(match) / kBatch;
  std::printf("mnist_lenet: %u/%u predictions match (%.1f%%); max |logit err| = %llu\n",
              match, kBatch, rate * 100.0,
              static_cast<unsigned long long>(max_abs_err));
  std::printf(
      "mnist_lenet: fc-chain 400-120-84-10 (batch=%u, scale=%u), sim e2e = %llu ns, "
      "comm = %llu bytes (both parties)\n",
      kBatch, kScale, static_cast<unsigned long long>(e2e_ns),
      static_cast<unsigned long long>(sim.channel0().bytes_sent() +
                                       sim.channel1().bytes_sent()));
  std::printf(
      "mnist_lenet: NOTE synthetic data (no MNIST on NCS); conv/pool layers land "
      "in M2 (im2col) - fc-subchain only\n");
  return (match == kBatch && max_abs_err == 0) ? 0 : 1;
}
