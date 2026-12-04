// tests/ops_conv_test.cc —— M2-6.3-4 ops/conv + ops/pool 测试
// （development-plan.md §6.3-4、§2.2 "Conv 统一 im2col → MatMul"、
// coding-standard.md §8；验证三层门第一/二层：明文对拍 + 协议仿真）
//
// 覆盖（任务书验收标准）：
// 1. im2col 重排对拍：明文 im2col（本文件参考实现）vs share 域 im2col
//    （经 SecureConv::online 的 im2col 路径——单方执行验证重排正确性）reveal
//    后一致（PBT 100 随机张量，含 pad/stride 配置）；
// 2. SecureConv 端到端对拍：随机输入+权重，3 配置（pad=0+s1；pad=2+s1——
//    LeNet same 型；pad=1+stride=2），协议 reveal vs 明文 conv oracle
//    （C++ 参考 conv，int64 域）——exact-match（定点 (s+s) 域内环积无环绕）；
// 3. bias 并入对拍（conv+bias vs oracle conv+bias）；
// 4. AvgPool 对拍：2 幂窗口（2x2：trunc log2(k) 路径——与明文 floor
//    语义 exact-match）+ 非 2 幂窗口（2x3：inv_k+trunc 路径——同 inv_k
//    语义 oracle exact-match + 与真实均值偏差上界断言）；
// 5. LeNet conv 前缀链对拍：conv(1→6,5x5,pad2)→avgpool2x2→conv(6→16,5x5,
//    pad0)→avgpool2x2→展平 400——对拍明文链 exact-match（M1 fc 链欠的
//    conv 前缀；补全后 MNIST 全网络就绪）。
//
// 形式：独立 assert main（ops_test.cc 同模式）；固定种子 Prg。
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"
#include "ops/conv/conv.h"
#include "ops/pool/maxpool.h"
#include "ops/pool/pool.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/truncation.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现头（SCL_REGISTER_BACKEND 所在 TU 的链接锚——ops_test.cc 同模式）。
#include "ops/backends/fss/relu_fss.h"
#include "ops/backends/ot/matmul_ot.h"

using namespace sharea;
using sharea::ops::SecureAvgPool;
using sharea::ops::SecureConv;
using sharea::ops::SecureMaxPool;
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

int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                                \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "ops_conv_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                  \
  } while (0)

sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x43, 0x4F, 0x4E, 0x56, 0x54, 0x45, 0x53, 0x54,
                                 0x21, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// ---- 明文参考 oracle ----

// 明文 im2col（C++ 参考实现）：x[C·H·W] -> col[C·k_h·k_w, out_h·out_w]
// （行主序 [c·k_h·k_w + kh·k_w + kw][oh·out_w + ow]——与 conv.cpp im2col_share
// 同布局；独立实现（直接套定义），对拍才有意义）。
std::vector<std::int64_t> plain_im2col(const std::vector<std::int64_t>& x,
                                        const sharea::ops::ConvParams& p,
                                        std::uint32_t out_h, std::uint32_t out_w) {
  const std::size_t kk = static_cast<std::size_t>(p.in_c) * p.k_h * p.k_w;
  const std::size_t ohw = static_cast<std::size_t>(out_h) * out_w;
  std::vector<std::int64_t> col(kk * ohw, 0);
  for (std::uint32_t c = 0; c < p.in_c; ++c) {
    for (std::uint32_t kh = 0; kh < p.k_h; ++kh) {
      for (std::uint32_t kw = 0; kw < p.k_w; ++kw) {
        const std::size_t row = (static_cast<std::size_t>(c) * p.k_h + kh) * p.k_w + kw;
        for (std::uint32_t oh = 0; oh < out_h; ++oh) {
          const long long ih = static_cast<long long>(oh) * p.stride_h + kh - p.pad_h;
          for (std::uint32_t ow = 0; ow < out_w; ++ow) {
            const long long iw = static_cast<long long>(ow) * p.stride_w + kw - p.pad_w;
            std::int64_t v = 0;
            if (ih >= 0 && iw >= 0 && static_cast<std::uint32_t>(ih) < p.in_h &&
                static_cast<std::uint32_t>(iw) < p.in_w) {
              v = x[(static_cast<std::size_t>(c) * p.in_h + static_cast<std::uint32_t>(ih)) *
                        p.in_w +
                    static_cast<std::uint32_t>(iw)];
            }
            col[row * ohw + static_cast<std::size_t>(oh) * out_w + ow] = v;
          }
        }
      }
    }
  }
  return col;
}

// 明文 conv oracle（int64 定点域；数据域设计保证无环绕）：y[oc,oh,ow] =
// Σ x·W + bias（**不截断**——对拍协议的 (s+s) 域输出）。
std::vector<std::int64_t> plain_conv(const std::vector<std::int64_t>& x,
                                      const std::vector<std::int64_t>& w,
                                      const std::vector<std::int64_t>* bias,
                                      const sharea::ops::ConvParams& p,
                                      std::uint32_t out_h, std::uint32_t out_w) {
  std::vector<std::int64_t> y(static_cast<std::size_t>(p.out_c) * out_h * out_w);
  for (std::uint32_t oc = 0; oc < p.out_c; ++oc) {
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
      for (std::uint32_t ow = 0; ow < out_w; ++ow) {
        std::int64_t acc = bias != nullptr ? (*bias)[oc] : 0;
        for (std::uint32_t c = 0; c < p.in_c; ++c) {
          for (std::uint32_t kh = 0; kh < p.k_h; ++kh) {
            for (std::uint32_t kw = 0; kw < p.k_w; ++kw) {
              const long long ih = static_cast<long long>(oh) * p.stride_h + kh - p.pad_h;
              const long long iw = static_cast<long long>(ow) * p.stride_w + kw - p.pad_w;
              if (ih < 0 || iw < 0 || ih >= static_cast<long long>(p.in_h) ||
                  iw >= static_cast<long long>(p.in_w)) {
                continue;
              }
              acc += x[(static_cast<std::size_t>(c) * p.in_h +
                        static_cast<std::size_t>(ih)) *
                           p.in_w +
                       static_cast<std::size_t>(iw)] *
                     w[((static_cast<std::size_t>(oc) * p.in_c + c) * p.k_h + kh) *
                           p.k_w +
                       kw];
            }
          }
        }
        y[(static_cast<std::size_t>(oc) * out_h + oh) * out_w + ow] = acc;
      }
    }
  }
  return y;
}

// 明文 AvgPool oracle：sum（窗口和，int64）——除法由调用方按路径语义处理。
std::vector<std::int64_t> plain_pool_sum(const std::vector<std::int64_t>& x,
                                         const sharea::ops::PoolParams& p,
                                         std::uint32_t out_h, std::uint32_t out_w) {
  std::vector<std::int64_t> sum(static_cast<std::size_t>(p.channels) * out_h * out_w);
  for (std::uint32_t c = 0; c < p.channels; ++c) {
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
      for (std::uint32_t ow = 0; ow < out_w; ++ow) {
        std::int64_t acc = 0;
        for (std::uint32_t kh = 0; kh < p.k_h; ++kh) {
          for (std::uint32_t kw = 0; kw < p.k_w; ++kw) {
            acc += x[(static_cast<std::size_t>(c) * p.in_h +
                      static_cast<std::size_t>(oh) * p.k_h + kh) *
                         p.in_w +
                     static_cast<std::size_t>(ow) * p.k_w + kw];
          }
        }
        sum[(static_cast<std::size_t>(c) * out_h + oh) * out_w + ow] = acc;
      }
    }
  }
  return sum;
}

// int64 算术右移（floor 语义；测试 oracle，与 arith_shift_public 同语义——
// 公开值上直接实现）。
std::int64_t shift_right(std::int64_t v, unsigned bits) {
  return v >> bits;  // 实现定义行为在 gcc/clang 均为算术右移（测试 oracle）
}

// ---- 协议执行 helper ----

// 定点随机向量（幅值 2^mag 位，正负各半；prg 驱动）。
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

const std::uint64_t kMaskSaltA = 0x9E3779B97F4A7C15ULL;
const std::uint64_t kMaskSaltB = 0xD1B54A32D192ED03ULL;

// words_of：从 prg 取 n 个词（便捷封装）。
std::vector<std::uint64_t> words_of(sharea::crypto::prg::Prg& prg, std::size_t n) {
  std::vector<std::uint64_t> w(n);
  prg.fill(w.data(), n);
  return w;
}

// ---- 1. im2col PBT（share 域重排 vs 明文参考，reveal 后一致）----
// 重排不可单方直接调用（conv 内部私有）——经端到端等价验证：W 取"选取行"
// 0/1 矩阵（W[oc][r] = [r == oc]，out_c = K = C·k_h·k_w），Beaver 环积的
// reveal = W·im2col(x)，即 y[oc][·] = col[oc][·]——全部 K 行 im2col 输出
// 逐元素可达对拍。100 轮随机形状（C/H/W/k/pad 收敛域）× 全元素 exact-match。
void test_im2col_pbt() {
  auto prg = make_test_prg(0xC1);
  for (int iter = 0; iter < 100; ++iter) {
    // 随机张量形状（域内收敛：C ≤ 3、H/W ∈ [5,10]、k ∈ {1,2,3}、pad ∈ {0,1,2}；
    // mod 结果 uint64 -> uint32 显式收窄（值域 ≤ 5，截断警告的值安全转换）。
    const std::uint64_t r1 = words_of(prg, 1)[0];
    const std::uint64_t r2 = words_of(prg, 1)[0];
    const std::uint64_t r3 = words_of(prg, 1)[0];
    const std::uint64_t r4 = words_of(prg, 1)[0];
    const std::uint64_t r5 = words_of(prg, 1)[0];
    const std::uint64_t r6 = words_of(prg, 1)[0];
    const std::uint64_t r7 = words_of(prg, 1)[0];
    const std::uint32_t C = 1 + static_cast<std::uint32_t>(r1 % 3);
    const std::uint32_t H = 5 + static_cast<std::uint32_t>(r2 % 6);
    const std::uint32_t W = 5 + static_cast<std::uint32_t>(r3 % 6);
    const std::uint32_t kh = 1 + static_cast<std::uint32_t>(r4 % 3);
    const std::uint32_t kw = 1 + static_cast<std::uint32_t>(r5 % 3);
    const std::uint32_t ph = static_cast<std::uint32_t>(r6 % 3);
    const std::uint32_t pw = static_cast<std::uint32_t>(r7 % 3);
    if (H + 2 * ph < kh || W + 2 * pw < kw) {
      continue;  // 空输出配置重采样
    }

    const std::uint32_t K = C * kh * kw;
    sharea::ops::ConvParams cp;
    cp.in_c = C;
    cp.in_h = H;
    cp.in_w = W;
    cp.out_c = K;  // 选取行矩阵：out_c = K（oc 遍历全部 K 个 im2col 行）
    cp.k_h = kh;
    cp.k_w = kw;
    cp.stride_h = 1;
    cp.stride_w = 1;
    cp.pad_h = ph;
    cp.pad_w = pw;

    const std::vector<std::int64_t> x = rand_fixed(prg, static_cast<std::size_t>(C) * H * W, 20);
    std::vector<std::int64_t> w(static_cast<std::size_t>(K) * K, 0);
    for (std::uint32_t oc = 0; oc < K; ++oc) {
      w[static_cast<std::size_t>(oc) * K + oc] = 1;  // 单位阵：y = im2col(x)
    }

    SecureConv conv2(cp, "ot");
    CHECK(conv2.meta() != nullptr);
    const std::uint32_t oh = conv2.out_h();
    const std::uint32_t ow = conv2.out_w();
    CHECK(oh > 0 && ow > 0);

    SimPair sim2(14);
    sim2.dealer_put_triple_matmul(1, K, K, oh * ow);
    CHECK(conv2.offline(sim2.ctx0()).is_ok());
    CHECK(conv2.offline(sim2.ctx1()).is_ok());

    const std::size_t chw = static_cast<std::size_t>(C) * H * W;
    std::vector<std::uint64_t> xu(chw), mx(chw);
    for (std::size_t i = 0; i < chw; ++i) {
      xu[i] = static_cast<std::uint64_t>(x[i]);
      mx[i] = kMaskSaltA * (i + 1);
    }
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), chw);
    std::vector<std::uint64_t> wu(w.size());
    for (std::size_t i = 0; i < w.size(); ++i) {
      wu[i] = static_cast<std::uint64_t>(w[i]);
    }
    std::vector<std::uint64_t> mw(w.size());
    for (std::size_t i = 0; i < mw.size(); ++i) {
      mw[i] = kMaskSaltB * (i + 3);
    }
    auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mw.data(), w.size());

    std::vector<Share> y0, y1;
    auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.first))));
      args.push_back(InputArg::from_share(Share(std::move(ws.first))));
      return conv2.online(ctx, std::move(args));
    };
    auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
      std::vector<InputArg> args;
      args.push_back(InputArg::from_share(Share(std::move(xs.second))));
      args.push_back(InputArg::from_share(Share(std::move(ws.second))));
      return conv2.online(ctx, std::move(args));
    };
    sharea::test::sim::run_pair_collect(&y0, &y1, sim2.ctx0(), sim2.ctx1(), run0, run1);
    CHECK(!y0.empty() && !y1.empty());

    // oracle：单位阵矩阵积 y[oc][·] = col[oc][·]（im2col 输出全部行可达）。
    const std::vector<std::int64_t> col = plain_im2col(x, cp, oh, ow);
    for (std::uint32_t oc = 0; oc < K; ++oc) {
      for (std::uint32_t o = 0; o < oh * ow; ++o) {
        const std::size_t idx = static_cast<std::size_t>(oc) * oh * ow + o;
        // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
        const std::uint64_t got = y0[0][idx] + y1[0][idx];
        CHECK(got ==
              static_cast<std::uint64_t>(col[static_cast<std::size_t>(oc) * oh * ow + o]));
      }
    }
  }
}

// ---- 2. SecureConv 端到端对拍（3 配置 + bias，exact-match）----
bool run_conv(const sharea::ops::ConvParams& p, const std::vector<std::int64_t>& x,
              const std::vector<std::int64_t>& w, const std::vector<std::int64_t>* bias,
              bool w_local_plain, std::vector<std::uint64_t>* y_revealed) {
  const unsigned scale = 14;
  SecureConv conv(p, "ot");
  if (conv.meta() == nullptr || conv.out_h() == 0) {
    return false;
  }
  const std::uint32_t oh = conv.out_h();
  const std::uint32_t ow = conv.out_w();

  SimPair sim(scale);
  sim.dealer_put_triple_matmul(1, p.out_c, p.in_c * p.k_h * p.k_w, oh * ow);
  if (conv.offline(sim.ctx0()).is_err() || conv.offline(sim.ctx1()).is_err()) {
    return false;
  }

  const std::size_t chw = static_cast<std::size_t>(p.in_c) * p.in_h * p.in_w;
  const std::size_t wlen = static_cast<std::size_t>(p.out_c) * p.in_c * p.k_h * p.k_w;
  std::vector<std::uint64_t> xu(chw), mx(chw);
  for (std::size_t i = 0; i < chw; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mx[i] = kMaskSaltA * (i + 1);
  }
  auto prg = make_test_prg(0xC2);
  std::vector<std::uint64_t> wu(wlen), mw(wlen), wm(wlen);
  for (std::size_t i = 0; i < wlen; ++i) {
    wu[i] = static_cast<std::uint64_t>(w[i]);
  }
  prg.fill(wm.data(), wlen);
  for (std::size_t i = 0; i < wlen; ++i) {
    mw[i] = wm[i];
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), chw);
  auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mw.data(), wlen);

  // bias 公开值缓冲：run_conv 作用域持有（InputArg 借用裸指针——make_args
  // 内的局部 vector 出作用域即亡，借用悬垂是 UAF；上提与此处其它 bu/wu 同域）。
  std::vector<std::uint64_t> bu;
  if (bias != nullptr) {
    bu.resize(p.out_c);
    for (std::uint32_t i = 0; i < p.out_c; ++i) {
      bu[i] = static_cast<std::uint64_t>((*bias)[i]);
    }
  }
  std::vector<Share> y0, y1;
  auto make_args = [&](sharea::AdditiveShareZ64Plain&& x_half,
                       sharea::AdditiveShareZ64Plain&& w_half, bool server_side) {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(x_half))));
    if (w_local_plain) {
      // LocalPlain W：server 传明文（壳内份额化 <W>_server = W）、
      // client 传 kShare 的 0 份额（conv.h 契约——<W>_client = 0，
      // 份额和 = W ✓；非 0 的 client 明文由壳显式拒绝）。
      if (server_side) {
        args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), wlen));
      } else {
        // client 侧 0 份额（<W>_client = 0——秘密份额语义合法（公开 0））。
        args.push_back(InputArg::from_share(
            Share(sharea::AdditiveShareZ64Plain(sharea::SecretVec(wlen, 0)))));
      }
    } else {
      args.push_back(InputArg::from_share(Share(std::move(w_half))));
    }
    if (bias != nullptr) {
      args.push_back(InputArg::from_plain(InputKind::kPublicConst, bu.data(), p.out_c));
    }
    return args;
  };
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    return conv.online(
        ctx, make_args(std::move(xs.first), std::move(ws.first), ctx.is_server()));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    return conv.online(
        ctx, make_args(std::move(xs.second), std::move(ws.second), ctx.is_server()));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  const std::size_t yn = static_cast<std::size_t>(p.out_c) * oh * ow;
  if (y0.empty() || y1.empty() || y0[0].size() != yn) {
    return false;
  }
  y_revealed->resize(yn);
  for (std::size_t i = 0; i < yn; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    (*y_revealed)[i] = y0[0][i] + y1[0][i];
  }
  return true;
}

void test_conv_against_plaintext() {
  struct Cfg {
    const char* name;
    std::uint32_t pad_h, pad_w, stride_h, stride_w;
  };
  const Cfg cfgs[3] = {
      {"pad0-stride1", 0, 0, 1, 1},
      {"pad2-stride1-lenet", 2, 2, 1, 1},
      {"pad1-stride2", 1, 1, 2, 2},
  };
  auto prg = make_test_prg(0xC3);
  for (int ci = 0; ci < 3; ++ci) {
    sharea::ops::ConvParams p;
    p.in_c = 3;
    p.in_h = 9;
    p.in_w = 8;
    p.out_c = 4;
    p.k_h = 3;
    p.k_w = 2;
    p.stride_h = cfgs[ci].stride_h;
    p.stride_w = cfgs[ci].stride_w;
    p.pad_h = cfgs[ci].pad_h;
    p.pad_w = cfgs[ci].pad_w;

    // 定点域：x 18-bit、W 12-bit 幅值——积 |y| ≤ 3·3·2·2^18·2^12 < 2^33
    // （headroom 域内，oracle int64 无环绕）。
    const std::vector<std::int64_t> x = rand_fixed(
        prg, static_cast<std::size_t>(p.in_c) * p.in_h * p.in_w, 18);
    const std::vector<std::int64_t> w = rand_fixed(
        prg, static_cast<std::size_t>(p.out_c) * p.in_c * p.k_h * p.k_w, 12);
    std::vector<std::int64_t> bias(p.out_c);
    for (std::uint32_t i = 0; i < p.out_c; ++i) {
      bias[i] = static_cast<std::int64_t>(words_of(prg, 1)[0] % 4096) - 2048;
    }

    SecureConv probe(p, "ot");
    CHECK(probe.meta() != nullptr);
    const std::uint32_t oh = probe.out_h();
    const std::uint32_t ow = probe.out_w();

    // 明文 oracle（无截断——(s+s) 域积；bias 版与无 bias 版分开对拍）。
    const auto expect = plain_conv(x, w, nullptr, p, oh, ow);
    const auto expect_b = plain_conv(x, w, &bias, p, oh, ow);

    // W 份额形态（无 bias）。
    std::vector<std::uint64_t> y_rev;
    CHECK(run_conv(p, x, w, nullptr, false, &y_rev));
    for (std::size_t i = 0; i < expect.size(); ++i) {
      CHECK(y_rev[i] == static_cast<std::uint64_t>(expect[i]));
    }
    // W LocalPlain + bias（server 明文形态 + 公开常量 bias）。
    CHECK(run_conv(p, x, w, &bias, true, &y_rev));
    for (std::size_t i = 0; i < expect_b.size(); ++i) {
      CHECK(y_rev[i] == static_cast<std::uint64_t>(expect_b[i]));
    }
    std::printf("ops_conv_test: conv cfg %s: PASS (%ux%ux%u -> %ux%ux%u)\n",
                cfgs[ci].name, p.in_c, oh, ow, p.out_c, oh, ow);
  }
}

// ---- 4. AvgPool 两路径对拍 ----
bool run_pool(const sharea::ops::PoolParams& p, const std::vector<std::int64_t>& x,
              std::vector<std::uint64_t>* y_revealed) {
  const unsigned scale = 14;
  SecureAvgPool pool(p);
  if (!pool.valid()) {
    return false;
  }
  const std::uint32_t oh = pool.out_h();
  const std::uint32_t ow = pool.out_w();

  SimPair sim(scale);
  // trunc 物料（路径按 k 定：2 幂 -> log2(k) 位；非 2 幂 -> s 位）。
  const std::uint32_t k = p.k_h * p.k_w;
  const std::size_t out_n = static_cast<std::size_t>(p.channels) * oh * ow;
  if (k > 1) {
    const unsigned bits =
        (k & (k - 1)) == 0 ? /*log2*/ [&] {
          unsigned b = 0;
          std::uint32_t t = k;
          while (t > 1) {
            t >>= 1;
            ++b;
          }
          return b;
        }()
                           : scale;
    sim.dealer_put_trunc(1, out_n, bits);
  }
  if (pool.offline(sim.ctx0()).is_err() || pool.offline(sim.ctx1()).is_err()) {
    return false;
  }

  const std::size_t chw = static_cast<std::size_t>(p.channels) * p.in_h * p.in_w;
  std::vector<std::uint64_t> xu(chw), mx(chw);
  for (std::size_t i = 0; i < chw; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mx[i] = kMaskSaltB * (i + 7);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), chw);

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    return pool.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    return pool.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != out_n) {
    return false;
  }
  y_revealed->resize(out_n);
  for (std::size_t i = 0; i < out_n; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    (*y_revealed)[i] = y0[0][i] + y1[0][i];
  }
  return true;
}

void test_avgpool() {
  const unsigned s = 14;
  auto prg = make_test_prg(0xC4);

  // ---- 路径 1：2 幂窗口（2x2，k=4——trunc log2(4)=2 位，floor 精确除法）----
  {
    sharea::ops::PoolParams p;
    p.channels = 3;
    p.in_h = 8;
    p.in_w = 6;
    p.k_h = 2;
    p.k_w = 2;
    const std::vector<std::int64_t> x = rand_fixed(
        prg, static_cast<std::size_t>(p.channels) * p.in_h * p.in_w, 20);
    std::vector<std::uint64_t> y;
    CHECK(run_pool(p, x, &y));
    const auto sum = plain_pool_sum(x, p, p.in_h / p.k_h, p.in_w / p.k_w);
    for (std::size_t i = 0; i < sum.size(); ++i) {
      // oracle：floor(sum/4)（算术右移 2 位——负数向 −∞；与 trunc 语义一致）。
      const std::int64_t expect = shift_right(sum[i], 2);
      CHECK(y[i] == static_cast<std::uint64_t>(expect));
    }
    std::printf("ops_conv_test: avgpool 2x2 (pow2 path): PASS\n");
  }

  // ---- 路径 2：非 2 幂窗口（2x3，k=6——inv_k+trunc 语义对拍 + 真实偏差断言）----
  {
    sharea::ops::PoolParams p;
    p.channels = 2;
    p.in_h = 6;
    p.in_w = 6;
    p.k_h = 2;
    p.k_w = 3;
    const std::vector<std::int64_t> x = rand_fixed(
        prg, static_cast<std::size_t>(p.channels) * p.in_h * p.in_w, 20);
    std::vector<std::uint64_t> y;
    CHECK(run_pool(p, x, &y));
    const auto sum = plain_pool_sum(x, p, p.in_h / p.k_h, p.in_w / p.k_w);
    // inv_k = round(2^s / 6)（与 pool.cpp 同式——语义对拍口径）。
    const std::int64_t inv_k = static_cast<std::int64_t>(
        (std::uint64_t(1) << s) / 6 + ((std::uint64_t(1) << s) % 6 + 3) / 6);
    std::uint64_t max_dev = 0;
    for (std::size_t i = 0; i < sum.size(); ++i) {
      // oracle 1（语义）：floor(sum·inv_k / 2^s)——与协议同式，exact-match。
      const std::int64_t expanded = sum[i] * inv_k;
      const std::int64_t expect = shift_right(expanded, s);
      CHECK(y[i] == static_cast<std::uint64_t>(expect));
      // oracle 2（真实均值偏差）：|y − sum/6| < 1 + |sum|/2^(s+1)。
      const double avg = static_cast<double>(sum[i]) / 6.0;
      const std::int64_t got = static_cast<std::int64_t>(y[i]);
      const double dev = std::fabs(static_cast<double>(got) - avg);
      const double bound = 1.0 + std::ldexp(static_cast<double>(std::llabs(sum[i])),
                                            -static_cast<int>(s + 1));
      CHECK(dev <= bound);
      const std::uint64_t diu = static_cast<std::uint64_t>(dev);
      if (diu > max_dev) {
        max_dev = diu;
      }
    }
    std::printf("ops_conv_test: avgpool 2x3 (non-pow2 path): PASS (max dev %llu)\n",
                static_cast<unsigned long long>(max_dev));
  }
}

// ---- 5. LeNet conv 前缀链对拍（conv→pool→conv→pool→展平 400）----
void test_lenet_conv_chain() {
  const unsigned s = 14;
  auto prg = make_test_prg(0xC5);

  // conv(1→6, 5x5, pad2, s1)：28x28 -> 28x28；pool2x2 -> 14x14；
  // conv(6→16, 5x5, pad0, s1)：14x14 -> 10x10；pool2x2 -> 5x5；展平 16·5·5 = 400。
  sharea::ops::ConvParams c1;
  c1.in_c = 1;
  c1.in_h = 28;
  c1.in_w = 28;
  c1.out_c = 6;
  c1.k_h = 5;
  c1.k_w = 5;
  c1.stride_h = 1;
  c1.stride_w = 1;
  c1.pad_h = 2;
  c1.pad_w = 2;
  sharea::ops::ConvParams c2;
  c2.in_c = 6;
  c2.in_h = 14;
  c2.in_w = 14;
  c2.out_c = 16;
  c2.k_h = 5;
  c2.k_w = 5;
  c2.stride_h = 1;
  c2.stride_w = 1;
  c2.pad_h = 0;
  c2.pad_w = 0;
  sharea::ops::PoolParams p1, p2;
  p1.channels = 6;
  p1.in_h = 28;
  p1.in_w = 28;
  p1.k_h = 2;
  p1.k_w = 2;
  p2.channels = 16;
  p2.in_h = 10;
  p2.in_w = 10;
  p2.k_h = 2;
  p2.k_w = 2;

  // 定点域：x 12-bit；W1/W2 8-bit。链中间量上界（含 trunc 收缩后的
  // (s+s) 域项——协议中间不截断 conv 输出，直接进 pool 的窗口和：
  // conv1 原环积 ≤ 25·2^12·2^8 = 2^23.x（(s+s) 域）；pool1 窗口和 ≤ 2^25；
  // pool1 输出（trunc log2(4)=2 后）≤ 2^23；conv2 环积 ≤ 25·6·2^23·2^8 <
  // 2^38；pool2 和 ≤ 2^40；输出 ≤ 2^38——全部 headroom 域内，oracle int64
  // 无环绕。明文链 oracle 的中间量与协议逐层同域（同式计算）。
  // **注意**：pool 的语义是"窗口和 trunc 收缩到定点域"（avg 语义），
  // conv2 的输入是 pool1 输出（定点域）——oracle 链必须同式。
  const std::vector<std::int64_t> x = rand_fixed(prg, 28 * 28, 12);
  const std::vector<std::int64_t> w1 = rand_fixed(prg, 6 * 25, 8);
  const std::vector<std::int64_t> w2 = rand_fixed(prg, 16 * 6 * 25, 8);

  // ---- 明文 oracle 链（与协议同式逐层）----
  // L1: conv1（(s+s) 域积）-> pool1（窗口和 >>2 = 定点域均值）。
  const auto cv1 = plain_conv(x, w1, nullptr, c1, 28, 28);
  const auto ps1 = plain_pool_sum(cv1, p1, 14, 14);
  std::vector<std::int64_t> pl1(6 * 14 * 14);
  for (std::size_t i = 0; i < ps1.size(); ++i) {
    pl1[i] = shift_right(ps1[i], 2);  // floor(sum/4)——trunc log2(4) 语义
  }
  // L2: conv2 -> pool2。
  const auto cv2 = plain_conv(pl1, w2, nullptr, c2, 10, 10);
  const auto ps2 = plain_pool_sum(cv2, p2, 5, 5);
  std::vector<std::int64_t> expect(16 * 5 * 5);
  for (std::size_t i = 0; i < ps2.size(); ++i) {
    expect[i] = shift_right(ps2[i], 2);
  }

  // ---- 协议链（SimPair；conv1 → pool1 → conv2 → pool2）----
  SimPair sim(s);
  sim.dealer_put_triple_matmul(1, 6, 25, 28 * 28);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(6) * 14 * 14, 2);
  sim.dealer_put_triple_matmul(1, 16, 6 * 25, 10 * 10);
  sim.dealer_put_trunc(1, static_cast<std::size_t>(16) * 5 * 5, 2);

  std::vector<std::uint64_t> xu(28 * 28), mx(28 * 28);
  for (std::size_t i = 0; i < xu.size(); ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mx[i] = kMaskSaltA * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), xu.size());
  auto to_u = [](const std::vector<std::int64_t>& v) {
    std::vector<std::uint64_t> u(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      u[i] = static_cast<std::uint64_t>(v[i]);
    }
    return u;
  };
  const auto w1_u = to_u(w1);
  const auto w2_u = to_u(w2);
  std::vector<std::uint64_t> m1(w1_u.size()), m2(w2_u.size());
  for (std::size_t i = 0; i < m1.size(); ++i) {
    m1[i] = kMaskSaltB * (i + 3);
  }
  auto wm = make_test_prg(0xC6);
  std::vector<std::uint64_t> w2_words(w2_u.size());
  wm.fill(w2_words.data(), w2_words.size());
  for (std::size_t i = 0; i < m2.size(); ++i) {
    m2[i] = w2_words[i];
  }
  auto w1s = sharea::split_secret<Z64, Plain>(w1_u.data(), m1.data(), w1_u.size());
  auto w2s = sharea::split_secret<Z64, Plain>(w2_u.data(), m2.data(), w2_u.size());

  SecureConv conv1(c1, "ot");
  SecureConv conv2(c2, "ot");
  SecureAvgPool pool1(p1);
  SecureAvgPool pool2(p2);
  CHECK(conv1.meta() != nullptr && conv2.meta() != nullptr);
  CHECK(pool1.valid() && pool2.valid());
  CHECK(conv1.offline(sim.ctx0()).is_ok() && conv1.offline(sim.ctx1()).is_ok());
  CHECK(pool1.offline(sim.ctx0()).is_ok() && pool1.offline(sim.ctx1()).is_ok());
  CHECK(conv2.offline(sim.ctx0()).is_ok() && conv2.offline(sim.ctx1()).is_ok());
  CHECK(pool2.offline(sim.ctx0()).is_ok() && pool2.offline(sim.ctx1()).is_ok());

  std::vector<Share> f0, f1;
  auto chain = [&](PartyCtx& ctx, sharea::AdditiveShareZ64Plain&& x_half,
                   sharea::AdditiveShareZ64Plain&& w1_half,
                   sharea::AdditiveShareZ64Plain&& w2_half) -> Result<std::vector<Share>> {
    // conv1（W 份额形态）。
    std::vector<InputArg> a1;
    a1.push_back(InputArg::from_share(Share(std::move(x_half))));
    a1.push_back(InputArg::from_share(Share(std::move(w1_half))));
    auto y1 = conv1.online(ctx, std::move(a1));
    if (y1.is_err()) {
      return y1;
    }
    auto y1s = y1.value()[0].as_z64_plain();
    if (y1s.is_err()) {
      return Result<std::vector<Share>>::err(y1s.error());
    }
    // pool1。
    std::vector<InputArg> a2;
    a2.push_back(InputArg::from_share(Share(std::move(y1s).value())));
    auto p1o = pool1.online(ctx, std::move(a2));
    if (p1o.is_err()) {
      return p1o;
    }
    auto p1s = p1o.value()[0].as_z64_plain();
    if (p1s.is_err()) {
      return Result<std::vector<Share>>::err(p1s.error());
    }
    // conv2。
    std::vector<InputArg> a3;
    a3.push_back(InputArg::from_share(Share(std::move(p1s).value())));
    a3.push_back(InputArg::from_share(Share(std::move(w2_half))));
    auto y2 = conv2.online(ctx, std::move(a3));
    if (y2.is_err()) {
      return y2;
    }
    auto y2s = y2.value()[0].as_z64_plain();
    if (y2s.is_err()) {
      return Result<std::vector<Share>>::err(y2s.error());
    }
    // pool2。
    std::vector<InputArg> a4;
    a4.push_back(InputArg::from_share(Share(std::move(y2s).value())));
    return pool2.online(ctx, std::move(a4));
  };
  sharea::test::sim::run_pair_collect(
      &f0, &f1, sim.ctx0(), sim.ctx1(),
      [&](PartyCtx& ctx) { return chain(ctx, std::move(xs.first), std::move(w1s.first), std::move(w2s.first)); },
      [&](PartyCtx& ctx) { return chain(ctx, std::move(xs.second), std::move(w1s.second), std::move(w2s.second)); });
  CHECK(!f0.empty() && !f1.empty());
  CHECK(f0[0].size() == 400);
  std::uint32_t mismatches = 0;
  for (std::size_t i = 0; i < 400; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t got = f0[0][i] + f1[0][i];
    if (got != static_cast<std::uint64_t>(expect[i])) {
      ++mismatches;
    }
  }
  CHECK(mismatches == 0);
  std::printf("ops_conv_test: lenet conv chain (conv6p2-pool-conv16p0-pool -> 400): "
              "%s (%u mismatches / 400)\n",
              mismatches == 0 ? "PASS" : "FAIL", mismatches);
}

}  // namespace

// ---- 6. MaxPool 对拍（协议精确——exact-match；组合壳经 ("relu","fss")）----
// 物料账单（maxpool.h 头注）：relu 关联物料 (k−1)·W 份（逐轮批量）。
bool run_maxpool(const sharea::ops::MaxPoolParams& p,
                 const std::vector<std::int64_t>& x,
                 std::vector<std::uint64_t>* y_revealed) {
  const unsigned scale = 14;
  SecureMaxPool pool(p, "fss");
  if (!pool.valid()) {
    return false;
  }
  const std::uint32_t oh = pool.out_h();
  const std::uint32_t ow = pool.out_w();
  const std::size_t w_count = static_cast<std::size_t>(p.channels) * oh * ow;
  const std::uint32_t k = p.k_h * p.k_w;

  SimPair sim(scale);
  // relu-fss 关联物料（make_relu_material_pair；逐轮批量 n = W·pairs ——
  // relu 一次 online(n) 消耗一份 shape(n) 物料，物料按轮批量给）。
  {
    std::uint32_t cur = k;
    while (cur > 1) {
      const std::uint32_t pairs = cur / 2;
      sim.dealer_put_relu(1, static_cast<std::size_t>(w_count) * pairs);
      cur = pairs + (cur % 2);
    }
  }

  if (pool.offline(sim.ctx0()).is_err() || pool.offline(sim.ctx1()).is_err()) {
    return false;
  }

  const std::size_t chw = static_cast<std::size_t>(p.channels) * p.in_h * p.in_w;
  std::vector<std::uint64_t> xu(chw), mx(chw);
  for (std::size_t i = 0; i < chw; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mx[i] = kMaskSaltB * (i + 11);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), chw);

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    return pool.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    return pool.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != w_count) {
    return false;
  }
  y_revealed->resize(w_count);
  for (std::size_t i = 0; i < w_count; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    (*y_revealed)[i] = y0[0][i] + y1[0][i];
  }
  return true;
}

// 明文 MaxPool oracle（int64 定点域）。
std::vector<std::int64_t> plain_maxpool(const std::vector<std::int64_t>& x,
                                        const sharea::ops::MaxPoolParams& p,
                                        std::uint32_t out_h, std::uint32_t out_w) {
  std::vector<std::int64_t> y(static_cast<std::size_t>(p.channels) * out_h * out_w);
  for (std::uint32_t c = 0; c < p.channels; ++c) {
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
      for (std::uint32_t ow = 0; ow < out_w; ++ow) {
        std::int64_t m = x[(static_cast<std::size_t>(c) * p.in_h +
                            static_cast<std::size_t>(oh) * p.k_h) *
                               p.in_w +
                           static_cast<std::size_t>(ow) * p.k_w];
        for (std::uint32_t kh = 0; kh < p.k_h; ++kh) {
          for (std::uint32_t kw = 0; kw < p.k_w; ++kw) {
            const std::int64_t v =
                x[(static_cast<std::size_t>(c) * p.in_h +
                    static_cast<std::size_t>(oh) * p.k_h + kh) *
                       p.in_w +
                   static_cast<std::size_t>(ow) * p.k_w + kw];
            if (v > m) {
              m = v;
            }
          }
        }
        y[(static_cast<std::size_t>(c) * out_h + oh) * out_w + ow] = m;
      }
    }
  }
  return y;
}

void test_maxpool() {
  auto prg = make_test_prg(0xC6);

  // 2x2 窗口（k=4：锦标赛 3 比较/窗口——任务书口径）。
  {
    sharea::ops::MaxPoolParams p;
    p.channels = 3;
    p.in_h = 8;
    p.in_w = 6;
    p.k_h = 2;
    p.k_w = 2;
    const std::vector<std::int64_t> x = rand_fixed(
        prg, static_cast<std::size_t>(p.channels) * p.in_h * p.in_w, 20);
    std::vector<std::uint64_t> y;
    CHECK(run_maxpool(p, x, &y));
    const auto expect = plain_maxpool(x, p, p.in_h / p.k_h, p.in_w / p.k_w);
    for (std::size_t i = 0; i < expect.size(); ++i) {
      // exact-match（协议精确——maxpool.h 头注精度语义声明）。
      CHECK(y[i] == static_cast<std::uint64_t>(expect[i]));
    }
    std::printf("ops_conv_test: maxpool 2x2: PASS\n");
  }

  // 2x3 窗口（k=6：奇元素轮空路径——5 比较/窗口）。
  {
    sharea::ops::MaxPoolParams p;
    p.channels = 2;
    p.in_h = 6;
    p.in_w = 6;
    p.k_h = 2;
    p.k_w = 3;
    const std::vector<std::int64_t> x = rand_fixed(
        prg, static_cast<std::size_t>(p.channels) * p.in_h * p.in_w, 20);
    std::vector<std::uint64_t> y;
    CHECK(run_maxpool(p, x, &y));
    const auto expect = plain_maxpool(x, p, p.in_h / p.k_h, p.in_w / p.k_w);
    for (std::size_t i = 0; i < expect.size(); ++i) {
      CHECK(y[i] == static_cast<std::uint64_t>(expect[i]));
    }
    std::printf("ops_conv_test: maxpool 2x3 (odd-bye path): PASS\n");
  }

  // 1x1 退化（k=1：恒等重排零轮）。
  {
    sharea::ops::MaxPoolParams p;
    p.channels = 1;
    p.in_h = 4;
    p.in_w = 4;
    p.k_h = 1;
    p.k_w = 1;
    const std::vector<std::int64_t> x = rand_fixed(
        prg, static_cast<std::size_t>(p.channels) * p.in_h * p.in_w, 20);
    std::vector<std::uint64_t> y;
    CHECK(run_maxpool(p, x, &y));
    const auto expect = plain_maxpool(x, p, 4, 4);
    for (std::size_t i = 0; i < expect.size(); ++i) {
      CHECK(y[i] == static_cast<std::uint64_t>(expect[i]));
    }
    std::printf("ops_conv_test: maxpool 1x1 (identity): PASS\n");
  }
}

int main() {
  test_conv_against_plaintext();
  test_avgpool();
  test_lenet_conv_chain();
  test_im2col_pbt();
  test_maxpool();
  if (g_failures == 0) {
    std::printf("ops_conv_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("ops_conv_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
