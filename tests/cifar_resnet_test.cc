// tests/cifar_resnet_test.cc —— M2-6.3-7 CIFAR ResNet-18 简化版 sim 链对拍测试
// （development-plan.md §6.3-7；验证三层门第一/二层：明文对拍 + 协议仿真）
//
// 测试化副本（examples/cifar_resnet 的核心逻辑缩小版）——不依赖 gen_data.py
// 的数据文件（测试内合成固定种子权重），验证 conv→relu→avgpool→fc 定点链
// 的两方仿真 vs 明文 oracle 对拍（exact-match）。
//
// 缩小网络结构（测试用最小可验证形态）：
//   conv(3→4, 3x3, s1, p1) → relu → avgpool 2x2 → fc(4·16·16=1024 → 10)
//   输入：3x32x32（CIFAR-10 尺寸），输出：10 logits
//
// 简化声明同 examples/cifar_resnet/cifar_resnet.cc（AvgPool 替代 MaxPool、
// 无 BatchNorm、合成权重）——此处验证全链路数值正确性。
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"
#include "ops/conv/conv.h"
#include "ops/matmul/matmul.h"
#include "ops/pool/pool.h"
#include "ops/relu/relu.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/truncation.h"
#include "sim/sim.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

// 后端链接锚。
#include "ops/backends/fss/relu_fss.h"
#include "ops/backends/ot/matmul_ot.h"

using namespace sharea;
using sharea::ops::SecureAvgPool;
using sharea::ops::SecureConv;
using sharea::ops::SecureMatMul;
using sharea::ops::SecureReLU;
using sharea::test::sim::SimPair;

namespace {

[[maybe_unused]] const volatile bool scl_tu_anchor = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_relu = [] {
  sharea::ops::backends::ReluFssBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                                \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "cifar_resnet_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                  \
  } while (0)

constexpr unsigned kScale = 14;
constexpr std::uint32_t kImgC = 3;
constexpr std::uint32_t kImgH = 32;
constexpr std::uint32_t kImgW = 32;
constexpr std::uint32_t kConvOut = 4;   // 缩小：4 通道（非 64）
constexpr std::uint32_t kNumClasses = 10;

const std::uint64_t kMaskSaltA = 0x9E3779B97F4A7C15ULL;
const std::uint64_t kMaskSaltB = 0xD1B54A32D192ED03ULL;

sharea::crypto::prg::Prg make_test_prg() {
  const std::uint8_t seed[16] = {0x43, 0x52, 0x53, 0x4E, 0x45, 0x54, 0x21, 0x00,
                                 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01};
  return sharea::crypto::prg::Prg(seed).derive_child(0x5253, 0);
}

// 定点随机向量（幅值 mag-bit，正负各半）。
std::vector<std::int64_t> rand_fixed(sharea::crypto::prg::Prg& prg, std::size_t n,
                                     unsigned mag) {
  std::vector<std::int64_t> v(n);
  std::vector<std::uint64_t> words(n);
  prg.fill(words.data(), n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t m = words[i] >> (64 - mag);
    v[i] = (words[i] & 1) ? -static_cast<std::int64_t>(m) : static_cast<std::int64_t>(m);
  }
  return v;
}

// ---- 明文 oracle 链 ----

// 明文 conv + trunc（同 cifar_resnet.cc 的 plain_conv_trunc，缩小版）
std::vector<std::int64_t> plain_conv_trunc(
    const std::vector<std::int64_t>& x, const std::vector<std::int64_t>& w,
    const std::vector<std::int64_t>& bias, std::uint32_t in_c, std::uint32_t out_c,
    std::uint32_t k_h, std::uint32_t k_w, std::uint32_t stride, std::uint32_t pad,
    std::uint32_t in_h, std::uint32_t in_w, std::uint32_t& out_h,
    std::uint32_t& out_w) {
  out_h = (in_h + 2 * pad - k_h) / stride + 1;
  out_w = (in_w + 2 * pad - k_w) / stride + 1;
  std::vector<std::int64_t> y(static_cast<std::size_t>(out_c) * out_h * out_w);
  for (std::uint32_t oc = 0; oc < out_c; ++oc) {
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
      for (std::uint32_t ow = 0; ow < out_w; ++ow) {
        std::int64_t acc = bias[oc];
        for (std::uint32_t c = 0; c < in_c; ++c) {
          for (std::uint32_t kh = 0; kh < k_h; ++kh) {
            for (std::uint32_t kw = 0; kw < k_w; ++kw) {
              const long long ih =
                  static_cast<long long>(oh) * stride + kh - pad;
              const long long iw =
                  static_cast<long long>(ow) * stride + kw - pad;
              if (ih < 0 || iw < 0 || ih >= static_cast<long long>(in_h) ||
                  iw >= static_cast<long long>(in_w)) {
                continue;
              }
              acc += x[(static_cast<std::size_t>(c) * in_h +
                        static_cast<std::size_t>(ih)) *
                           in_w +
                       static_cast<std::size_t>(iw)] *
                     w[((static_cast<std::size_t>(oc) * in_c + c) * k_h + kh) *
                           k_w +
                       kw];
            }
          }
        }
        y[(static_cast<std::size_t>(oc) * out_h + oh) * out_w + ow] = acc >> kScale;
      }
    }
  }
  return y;
}

std::vector<std::int64_t> plain_relu(const std::vector<std::int64_t>& x) {
  std::vector<std::int64_t> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    y[i] = x[i] > 0 ? x[i] : 0;
  }
  return y;
}

std::vector<std::int64_t> plain_avgpool_2x2(
    const std::vector<std::int64_t>& x, std::uint32_t channels,
    std::uint32_t in_h, std::uint32_t in_w, std::uint32_t& out_h,
    std::uint32_t& out_w) {
  out_h = in_h / 2;
  out_w = in_w / 2;
  std::vector<std::int64_t> y(static_cast<std::size_t>(channels) * out_h * out_w);
  for (std::uint32_t c = 0; c < channels; ++c) {
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
      for (std::uint32_t ow = 0; ow < out_w; ++ow) {
        std::int64_t sum = 0;
        for (std::uint32_t kh = 0; kh < 2; ++kh) {
          for (std::uint32_t kw = 0; kw < 2; ++kw) {
            sum += x[(static_cast<std::size_t>(c) * in_h +
                      static_cast<std::size_t>(oh) * 2 + kh) *
                         in_w +
                     static_cast<std::size_t>(ow) * 2 + kw];
          }
        }
        y[(static_cast<std::size_t>(c) * out_h + oh) * out_w + ow] = sum >> 2;
      }
    }
  }
  return y;
}

std::vector<std::int64_t> plain_fc(const std::vector<std::int64_t>& x,
                                    const std::vector<std::int64_t>& w,
                                    const std::vector<std::int64_t>& b,
                                    std::uint32_t in_f, std::uint32_t out_f) {
  std::vector<std::int64_t> y(out_f);
  for (std::uint32_t j = 0; j < out_f; ++j) {
    std::int64_t acc = 0;
    for (std::uint32_t t = 0; t < in_f; ++t) {
      acc += x[t] * w[static_cast<std::size_t>(t) * out_f + j];
    }
    // 与协议同式：先 trunc s、后加 bias（mnist_lenet fc_one_layer 同模式）
    y[j] = (acc >> kScale) + b[j];
  }
  return y;
}

}  // namespace

int main() {
  auto prg = make_test_prg();
  const std::size_t chw = static_cast<std::size_t>(kImgC) * kImgH * kImgW;

  // ---- 合成数据 ----
  // x: 12-bit 幅值；W: 8-bit 幅值；fc W: 8-bit
  const std::vector<std::int64_t> x = rand_fixed(prg, chw, 12);
  // conv: 3->4, 3x3, s1, p1
  const std::vector<std::int64_t> conv_w =
      rand_fixed(prg, static_cast<std::size_t>(kConvOut) * kImgC * 9, 8);
  std::vector<std::int64_t> conv_b = rand_fixed(prg, kConvOut, 8);

  // conv output: 3x3 s1 p1 on 32x32 -> 32x32
  const std::uint32_t conv_oh = (kImgH + 2 - 3) / 1 + 1;  // 32
  const std::uint32_t conv_ow = (kImgW + 2 - 3) / 1 + 1;  // 32
  // avgpool 2x2 -> 16x16
  const std::uint32_t pool_oh = conv_oh / 2;  // 16
  const std::uint32_t pool_ow = conv_ow / 2;  // 16
  const std::uint32_t fc_in = kConvOut * pool_oh * pool_ow;  // 4*16*16=1024

  const std::vector<std::int64_t> fc_w =
      rand_fixed(prg, static_cast<std::size_t>(fc_in) * kNumClasses, 8);
  std::vector<std::int64_t> fc_b = rand_fixed(prg, kNumClasses, 8);

  // ---- 明文 oracle 链 ----
  std::uint32_t oh, ow;
  const auto cv = plain_conv_trunc(x, conv_w, conv_b, kImgC, kConvOut, 3, 3, 1, 1,
                                    kImgH, kImgW, oh, ow);
  CHECK(oh == conv_oh && ow == conv_ow);
  const auto r1 = plain_relu(cv);
  const auto pl = plain_avgpool_2x2(r1, kConvOut, conv_oh, conv_ow, oh, ow);
  CHECK(oh == pool_oh && ow == pool_ow);
  const auto logits_p = plain_fc(pl, fc_w, fc_b, fc_in, kNumClasses);

  // ---- 协议链（SimPair）----
  SimPair sim(kScale);
  // 物料预备
  sim.dealer_put_triple_matmul(1, kConvOut, kImgC * 9, conv_oh * conv_ow);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kConvOut) * conv_oh * conv_ow,
                       kScale);
  sim.dealer_put_relu(1, static_cast<std::size_t>(kConvOut) * conv_oh * conv_ow);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(kConvOut) * pool_oh * pool_ow,
                       2);  // avgpool 2x2 trunc log2(4)=2
  sim.dealer_put_triple_matmul(1, 1, fc_in, kNumClasses);
  sim.dealer_put_trunc(1, kNumClasses, kScale);

  // x 份额拆分
  std::vector<std::uint64_t> xu(chw), mx(chw);
  for (std::size_t i = 0; i < chw; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mx[i] = kMaskSaltA * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), chw);

  // conv W 环表示 + 份额拆分
  const auto to_u = [](const std::vector<std::int64_t>& v) {
    std::vector<std::uint64_t> u(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      u[i] = static_cast<std::uint64_t>(v[i]);
    }
    return u;
  };
  const auto conv_w_u = to_u(conv_w);
  std::vector<std::uint64_t> conv_mw(conv_w_u.size());
  for (std::size_t i = 0; i < conv_mw.size(); ++i) {
    conv_mw[i] = kMaskSaltB * (i + 3);
  }
  auto conv_ws =
      sharea::split_secret<Z64, Plain>(conv_w_u.data(), conv_mw.data(), conv_w_u.size());

  // fc W 环表示 + 份额拆分
  const auto fc_w_u = to_u(fc_w);
  std::vector<std::uint64_t> fc_mw(fc_w_u.size());
  for (std::size_t i = 0; i < fc_mw.size(); ++i) {
    fc_mw[i] = kMaskSaltB * (i + 7);
  }
  auto fc_ws =
      sharea::split_secret<Z64, Plain>(fc_w_u.data(), fc_mw.data(), fc_w_u.size());

  // bias 环表示（kPublicConst）
  std::vector<std::uint64_t> conv_bu(kConvOut);
  for (std::uint32_t i = 0; i < kConvOut; ++i) {
    conv_bu[i] = static_cast<std::uint64_t>(conv_b[i]);
  }
  std::vector<std::uint64_t> fc_bu(kNumClasses);
  for (std::uint32_t i = 0; i < kNumClasses; ++i) {
    fc_bu[i] = static_cast<std::uint64_t>(fc_b[i]);
  }

  // ---- 协议链执行 ----
  SecureConv conv(sharea::ops::ConvParams{kImgC, kImgH, kImgW, kConvOut, 3, 3, 1, 1,
                                       1, 1}, "ot");
  SecureAvgPool pool(sharea::ops::PoolParams{kConvOut, conv_oh, conv_ow, 2, 2});
  SecureMatMul mm({1, fc_in, kNumClasses}, "ot");
  SecureReLU relu_conv(static_cast<std::uint32_t>(kConvOut) * conv_oh * conv_ow,
                       "fss");
  CHECK(conv.meta() != nullptr);
  CHECK(pool.valid());
  CHECK(mm.meta() != nullptr);
  CHECK(conv.offline(sim.ctx0()).is_ok() && conv.offline(sim.ctx1()).is_ok());
  CHECK(pool.offline(sim.ctx0()).is_ok() && pool.offline(sim.ctx1()).is_ok());
  CHECK(mm.offline(sim.ctx0()).is_ok() && mm.offline(sim.ctx1()).is_ok());
  CHECK(relu_conv.offline(sim.ctx0()).is_ok() &&
        relu_conv.offline(sim.ctx1()).is_ok());

  std::vector<Share> logits0, logits1;
  auto chain = [&](PartyCtx& ctx,
                   AdditiveShareZ64Plain&& x_half,
                   AdditiveShareZ64Plain&& conv_w_half,
                   AdditiveShareZ64Plain&& fc_w_half)
      -> Result<std::vector<Share>> {
    // conv（W 份额形态 + bias kPublicConst）
    std::vector<InputArg> a1;
    a1.push_back(InputArg::from_share(Share(std::move(x_half))));
    a1.push_back(InputArg::from_share(Share(std::move(conv_w_half))));
    a1.push_back(InputArg::from_plain(InputKind::kPublicConst, conv_bu.data(),
                                       kConvOut));
    auto y1 = conv.online(ctx, std::move(a1));
    if (y1.is_err()) return y1;
    auto y1s = y1.value()[0].as_z64_plain();
    if (y1s.is_err()) return Result<std::vector<Share>>::err(y1s.error());

    // trunc s
    auto t1 = sharea::share::trunc_share(y1s.value(), kScale, ctx.party(), ctx.pool());
    if (t1.is_err()) return Result<std::vector<Share>>::err(t1.error());

    // relu
    std::vector<InputArg> a2;
    a2.push_back(InputArg::from_share(Share(std::move(t1.value()))));
    auto re_out = relu_conv.online(ctx, std::move(a2));
    if (re_out.is_err()) return re_out;
    auto r1s = re_out.value()[0].as_z64_plain();
    if (r1s.is_err()) return Result<std::vector<Share>>::err(r1s.error());

    // avgpool 2x2
    std::vector<InputArg> a3;
    a3.push_back(InputArg::from_share(Share(std::move(r1s.value()))));
    auto p1 = pool.online(ctx, std::move(a3));
    if (p1.is_err()) return p1;
    auto p1s = p1.value()[0].as_z64_plain();
    if (p1s.is_err()) return Result<std::vector<Share>>::err(p1s.error());

    // fc（W 份额形态）
    std::vector<InputArg> a4;
    a4.push_back(InputArg::from_share(Share(std::move(p1s.value()))));
    a4.push_back(InputArg::from_share(Share(std::move(fc_w_half))));
    auto y2 = mm.online(ctx, std::move(a4));
    if (y2.is_err()) return y2;
    auto y2s = y2.value()[0].as_z64_plain();
    if (y2s.is_err()) return Result<std::vector<Share>>::err(y2s.error());

    // trunc s
    auto t2 = sharea::share::trunc_share(y2s.value(), kScale, ctx.party(), ctx.pool());
    if (t2.is_err()) return Result<std::vector<Share>>::err(t2.error());

    // bias 并入（P0 加 bias、P1 不动）
    if (ctx.party_id() == 0) {
      std::vector<std::uint64_t> vals(t2.value().size());
      for (std::size_t i = 0; i < vals.size(); ++i) {
        vals[i] = t2.value()[i];
      }
      for (std::uint32_t j = 0; j < kNumClasses; ++j) {
        // SCL_WRAPAROUND: 环加法（bias 并入），有意环绕。
        vals[j] += fc_bu[j];
      }
      sharea::SecretVec payload(vals.begin(), vals.end());
      t2.value().rebind(std::move(payload));
    }

    std::vector<Share> out;
    out.push_back(sharea::Share(std::move(t2.value())));
    return Result<std::vector<Share>>::ok(std::move(out));
  };

  sharea::test::sim::run_pair_collect(
      &logits0, &logits1, sim.ctx0(), sim.ctx1(),
      [&](PartyCtx& ctx) {
        return chain(ctx, std::move(xs.first), std::move(conv_ws.first),
                     std::move(fc_ws.first));
      },
      [&](PartyCtx& ctx) {
        return chain(ctx, std::move(xs.second), std::move(conv_ws.second),
                     std::move(fc_ws.second));
      });

  CHECK(!logits0.empty() && !logits1.empty());
  CHECK(logits0[0].size() == kNumClasses);

  // 对拍
  std::uint32_t mismatches = 0;
  std::uint64_t max_err = 0;
  for (std::uint32_t j = 0; j < kNumClasses; ++j) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t got = logits0[0][j] + logits1[0][j];
    const std::int64_t got_signed = static_cast<std::int64_t>(got);
    const std::int64_t diff =
        got_signed > logits_p[j] ? got_signed - logits_p[j] : logits_p[j] - got_signed;
    if (static_cast<std::uint64_t>(diff) > max_err) max_err = static_cast<std::uint64_t>(diff);
    if (diff != 0) ++mismatches;
  }
  CHECK(mismatches == 0);

  // argmax 对拍
  std::uint32_t pred_proto = 0, pred_plain = 0;
  for (std::uint32_t j = 0; j < kNumClasses; ++j) {
    const std::int64_t got =
        static_cast<std::int64_t>(logits0[0][j] + logits1[0][j]);
    const std::int64_t best_proto = static_cast<std::int64_t>(
        logits0[0][pred_proto] + logits1[0][pred_proto]);
    if (got > best_proto) pred_proto = j;
    if (logits_p[j] > logits_p[pred_plain]) pred_plain = j;
  }
  CHECK(pred_proto == pred_plain);

  std::printf("cifar_resnet_test: conv%d->relu->pool2x2->fc(%u->%u): "
              "%s (%u mismatches / %u, max err %llu, pred %u vs %u)\n",
              kConvOut, fc_in, kNumClasses,
              mismatches == 0 ? "PASS" : "FAIL", mismatches, kNumClasses,
              static_cast<unsigned long long>(max_err), pred_proto, pred_plain);

  if (g_failures == 0) {
    std::printf("cifar_resnet_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("cifar_resnet_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
