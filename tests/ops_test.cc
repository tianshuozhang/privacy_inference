// tests/ops_test.cc —— M1-6.1-7 ops kernel 测试（development-plan.md §6.1-7、
// coding-standard.md §8；验证三层门之第一/二层：明文对拍 + 协议仿真）
//
// 覆盖（任务书验收标准）：
// 1. 注册表集成：list_backends("matmul") 含 "ot"、("relu") 含 "fss"、
//    SecurityLevel 元数据（SemiHonest/kPlain）；
// 2. matmul 明文对拍（§4.4 第一层）：固定种子随机 x(4×8)、W(8×6)（定点 s=14
//    headroom 域内）→ SecureMatMul online（SimPair 双方；W 双方份额 + server
//    LocalPlain 两形态——LocalPlain 时 client 侧传 0 份额（W 的加法份额化
//    视角：W + 0 = W；W 明文仅 server 使用、绝不上信道））→ reveal 对拍明文
//    int128 矩阵积（mod 2^64——Beaver 环积精确）；
// 3. relu 对拍：负/零/正/±1 ulp/大幅值边界 + PBT 100 随机（x 符号 × R 半域
//    四象限：R 由 dealer Prg 流决定，100 次独立物料推进统计覆盖两半域）；
// 4. mini 网络层链（§4.4 第二层）：y = ReLU(trunc(x·W))（matmul → trunc →
//    relu 定点链）对拍明文链（int128 oracle + 算术右移 + max(0,·)）；
// 5. triple 物料不足错误路径（kMaterialShortage）；
// 6. 定点 headroom 断言（量化 encode/decode 往返 + 超域拒绝）。
//
// 形式：独立 assert main（GoogleTest 不引入，任务约束）；固定种子 Prg。
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"
#include "ops/matmul/matmul.h"
#include "ops/relu/relu.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/quantize.h"
#include "share/triple.h"
#include "share/truncation.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现头（SCL_REGISTER_BACKEND 所在 TU 的链接锚 + 生成器入口）。
#include "ops/backends/fss/material_gen.h"
#include "ops/backends/fss/relu_fss.h"
#include "ops/backends/gc/material_gen.h"
#include "ops/backends/gc/relu_gc.h"
#include "ops/backends/he/matmul_he.h"
#include "ops/backends/ot/material_gen.h"
#include "ops/backends/ot/matmul_ot.h"

using namespace sharea;
using sharea::ops::SecureMatMul;
using sharea::ops::SecureReLU;
using sharea::test::sim::SimPair;

// ---- 静态库 TU 拉入锚（主文档 §5.3-1 注册表工程约束）----
// 自注册对象所在 TU 若无被引用符号，静态链接会整 TU 丢弃（注册表空——
// NCS 实测踩中）。显式引用各类的一个符号强制拉入：
namespace {

// meta() 虚调用（非内联逃逸点弱引用不可靠——直接构造实例取成员函数结果）。
[[maybe_unused]] const volatile bool scl_tu_anchor_matmul_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_relu_fss = [] {
  sharea::ops::backends::ReluFssBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_matmul_he = [] {
  sharea::ops::backends::MatMulHeBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

}  // namespace

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                                \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "ops_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                  \
  } while (0)

// 测试 PRG（固定种子；域区分各用例）。
sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x4F, 0x50, 0x53, 0x54, 0x45, 0x53, 0x54, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// 明文矩阵积 oracle（int64 累加；-Wpedantic 禁 __int128——测试数据域设计
// 保证 |Σ x·w| < 2^62（headroom），int64 累加无环绕，与任意精度 oracle 一致）。
std::vector<std::int64_t> plain_matmul(const std::vector<std::int64_t>& x,
                                       const std::vector<std::int64_t>& w, std::uint32_t m,
                                       std::uint32_t k, std::uint32_t n) {
  std::vector<std::int64_t> y(static_cast<std::size_t>(m) * n);
  for (std::uint32_t i = 0; i < m; ++i) {
    for (std::uint32_t j = 0; j < n; ++j) {
      std::int64_t acc = 0;
      for (std::uint32_t t = 0; t < k; ++t) {
        acc += x[i * k + t] * w[t * n + j];
      }
      y[i * n + j] = acc;
    }
  }
  return y;
}

// ---- 1. 注册表集成 ----
void test_registry_integration() {
  bool has_ot = false;
  for (const auto& meta : sharea::list_backends("matmul")) {
    if (meta.id.backend_name == "ot") {
      has_ot = true;
      CHECK(meta.security == SecurityLevel::kSemiHonest);
      CHECK(meta.auth_compat == AuthId::kPlain);
    }
  }
  CHECK(has_ot);  // SCL_REGISTER_BACKEND 生效（backends TU 已链接）

  bool has_fss = false;
  for (const auto& meta : sharea::list_backends("relu")) {
    if (meta.id.backend_name == "fss") {
      has_fss = true;
      CHECK(meta.security == SecurityLevel::kSemiHonest);
      CHECK(meta.auth_compat == AuthId::kPlain);
    }
  }
  CHECK(has_fss);
}

// ---- matmul 协议执行核心（双方 SimPair → reveal y = x·W 环积）----
// silent_source=true：矩阵 triple 物料改由 dealer_put_triple_matmul_silent
// 交互式生成（批次 1 债务接线——在线阶段代码零改动的无感替换验证：本函数
// offline/online 路径与 dealer 版逐行相同，仅物料的来源不同，§5.3 机制三）。
bool run_matmul(const std::vector<std::int64_t>& x, const std::vector<std::int64_t>& w,
                std::uint32_t m, std::uint32_t k, std::uint32_t n, bool w_local_plain,
                std::vector<std::uint64_t>* y_revealed, bool silent_source = false) {
  const unsigned scale = 14;
  SimPair sim(scale);
  if (silent_source) {
    sim.dealer_put_triple_matmul_silent(1, m, k, n);
  } else {
    sim.dealer_put_triple_matmul(1, m, k, n);
  }

  // x/W 明文 → 环表示 + 拆分（份额 mask：测试 PRG）。
  auto prg = make_test_prg(0xA0);
  const std::size_t xk = static_cast<std::size_t>(m) * k;
  const std::size_t kn = static_cast<std::size_t>(k) * n;
  std::vector<std::uint64_t> xu(xk), mask_x(xk), wu(kn), mask_w(kn), words(kn);
  for (std::size_t i = 0; i < xk; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mask_x[i] = 0x9E3779B97F4A7C15ULL * (i + 1);
  }
  prg.fill(words.data(), kn);
  for (std::size_t i = 0; i < kn; ++i) {
    wu[i] = static_cast<std::uint64_t>(w[i]);
    mask_w[i] = words[i];
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask_x.data(), xk);
  auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mask_w.data(), kn);

  SecureMatMul mm({m, k, n}, "ot");
  if (mm.meta() == nullptr) {
    return false;
  }
  if (mm.offline(sim.ctx0()).is_err() || mm.offline(sim.ctx1()).is_err()) {
    return false;
  }

  // W 形态：
  // - 双方份额模式：server/ws.first、client/ws.second（kShare）；
  // - server LocalPlain 模式：server 传 W 明文（kLocalPlain——协议内部
  //   视 <W>_server = W）；client 传 **kShare 的 0 份额**（<W>_client = 0：
  //   加法份额语义 W + 0 = W——W 明文绝不上信道）。
  std::vector<std::uint64_t> w_zero(kn, 0);
  auto w_zero_share = sharea::split_secret<Z64, Plain>(w_zero.data(), w_zero.data(), kn);

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    if (w_local_plain) {
      args.push_back(InputArg::from_plain(InputKind::kLocalPlain, wu.data(), kn));
    } else {
      args.push_back(InputArg::from_share(Share(std::move(ws.first))));
    }
    return mm.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    if (w_local_plain) {
      args.push_back(InputArg::from_share(Share(std::move(w_zero_share.second))));
    } else {
      args.push_back(InputArg::from_share(Share(std::move(ws.second))));
    }
    return mm.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != static_cast<std::size_t>(m) * n) {
    return false;
  }
  y_revealed->resize(y0[0].size());
  for (std::size_t i = 0; i < y0[0].size(); ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    (*y_revealed)[i] = y0[0][i] + y1[0][i];
  }
  return true;
}

// ---- 2. matmul 明文对拍（W 份额 + server LocalPlain 两形态）----
void test_matmul_against_plaintext() {
  constexpr std::uint32_t m = 4, k = 8, n = 6;
  auto prg = make_test_prg(0xA1);
  // 定点域内的 x/W（30-bit 幅值：x·W 的 k 项积 ≤ 2^30·2^30·8 = 2^63 边界内
  // ——收紧到 29-bit：积 < 2^58 headroom 充裕）。
  std::vector<std::int64_t> x(static_cast<std::size_t>(m) * k);
  std::vector<std::int64_t> w(static_cast<std::size_t>(k) * n);
  std::vector<std::uint64_t> words(64);
  prg.fill(words.data(), 64);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::uint64_t mag = words[i % 64] >> 35;  // 29-bit 幅值
    x[i] = (words[i % 64] & 1) ? -static_cast<std::int64_t>(mag)
                               : static_cast<std::int64_t>(mag);
  }
  for (std::size_t i = 0; i < w.size(); ++i) {
    const std::uint64_t mag = words[(i + 17) % 64] >> 35;
    w[i] = (words[(i + 17) % 64] & 2) ? -static_cast<std::int64_t>(mag)
                                       : static_cast<std::int64_t>(mag);
  }

  const std::vector<std::int64_t> expect = plain_matmul(x, w, m, k, n);

  for (int mode = 0; mode < 2; ++mode) {
    std::vector<std::uint64_t> y_rev;
    CHECK(run_matmul(x, w, m, k, n, /*w_local_plain=*/(mode == 1), &y_rev));
    for (std::size_t i = 0; i < expect.size(); ++i) {
      // Beaver 环积 == int128 明文积（mod 2^64——数据域内无环绕，严格相等）。
      CHECK(y_rev[i] == static_cast<std::uint64_t>(expect[i]));
    }
  }
}

// ---- 2b. silent matmul triple 端到端对拍（批次 1 债务：交互式物源接线）----
// 物料源换 make_triple_matmul_silent（Silent OT raw correlate 直构矩阵
// triple），在线阶段代码零改动（run_matmul 仅 put 物料的来源不同——
// §5.3 机制三：acquire 键 + online 协议全部不变）。对拍明文 int128 矩阵积。
void test_matmul_silent_triple_against_plaintext() {
  constexpr std::uint32_t m = 2, k = 3, n = 2;  // 小矩阵（OT 数 = 128·MK）
  auto prg = make_test_prg(0xA3);
  // 29-bit 幅值定点域（与 run_matmul 对拍组同 headroom 设计）。
  std::vector<std::int64_t> x(static_cast<std::size_t>(m) * k);
  std::vector<std::int64_t> w(static_cast<std::size_t>(k) * n);
  std::vector<std::uint64_t> words(64);
  prg.fill(words.data(), 64);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::uint64_t mag = words[i % 64] >> 35;
    x[i] = (words[i % 64] & 1) ? -static_cast<std::int64_t>(mag)
                               : static_cast<std::int64_t>(mag);
  }
  for (std::size_t i = 0; i < w.size(); ++i) {
    const std::uint64_t mag = words[(i + 17) % 64] >> 35;
    w[i] = (words[(i + 17) % 64] & 2) ? -static_cast<std::int64_t>(mag)
                                      : static_cast<std::int64_t>(mag);
  }

  const std::vector<std::int64_t> expect = plain_matmul(x, w, m, k, n);

  for (int mode = 0; mode < 2; ++mode) {
    std::vector<std::uint64_t> y_rev;
    CHECK(run_matmul(x, w, m, k, n, /*w_local_plain=*/(mode == 1), &y_rev,
                     /*silent_source=*/true));
    for (std::size_t i = 0; i < expect.size(); ++i) {
      CHECK(y_rev[i] == static_cast<std::uint64_t>(expect[i]));
    }
  }
  std::printf("ops_test: matmul silent-triple source (W share + LocalPlain) PASS\n");
}

// ---- 3. relu 对拍（负/零/正/边界 + PBT 100）----
bool run_relu(const std::vector<std::int64_t>& x_in,
              std::vector<std::uint64_t>* y_revealed) {
  const unsigned scale = 14;
  const std::size_t ne = x_in.size();
  SimPair sim(scale);
  sim.dealer_put_relu(1, ne);

  std::vector<std::uint64_t> xu(ne), mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    xu[i] = static_cast<std::uint64_t>(x_in[i]);
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);

  SecureReLU relu(static_cast<std::uint32_t>(ne), "fss");
  if (relu.meta() == nullptr) {
    return false;
  }
  if (relu.offline(sim.ctx0()).is_err() || relu.offline(sim.ctx1()).is_err()) {
    return false;
  }

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    return relu.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    return relu.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != ne) {
    return false;
  }
  y_revealed->resize(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    (*y_revealed)[i] = y0[0][i] + y1[0][i];
  }
  return true;
}

void test_relu_against_plaintext() {
  const std::int64_t s = std::int64_t(1) << 14;
  // 负/零/正/±1 ulp/大幅值（headroom 域内）边界。
  const std::vector<std::int64_t> x = {
      -1000 * s, -1, -s, 0,  1,          s,           1000 * s,
      -(std::int64_t(1) << 40), std::int64_t(1) << 40,
      -(std::int64_t(1) << 46), std::int64_t(1) << 46,
      -7,        7,
  };
  std::vector<std::uint64_t> y;
  CHECK(run_relu(x, &y));
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::int64_t expect = x[i] > 0 ? x[i] : 0;
    CHECK(y[i] == static_cast<std::uint64_t>(expect));
  }

  // PBT：100 轮 × 16 元素（47-bit 幅值随机符号；覆盖 x 符号 × R 半域四象限
  // ——R 由 dealer 流推进，各轮独立）。
  auto prg = make_test_prg(0xB1);
  const std::size_t ne = 16;
  std::vector<std::int64_t> xp(ne);
  std::vector<std::uint64_t> words(ne);
  for (int iter = 0; iter < 100; ++iter) {
    prg.fill(words.data(), ne);
    for (std::size_t i = 0; i < ne; ++i) {
      const std::uint64_t mag = words[i] >> 17;  // 47-bit 幅值
      xp[i] = (words[i] & 1) ? -static_cast<std::int64_t>(mag)
                             : static_cast<std::int64_t>(mag);
    }
    std::vector<std::uint64_t> yr;
    CHECK(run_relu(xp, &yr));
    for (std::size_t i = 0; i < ne; ++i) {
      const std::int64_t expect = xp[i] > 0 ? xp[i] : 0;
      CHECK(yr[i] == static_cast<std::uint64_t>(expect));
    }
  }
}

// ---- 4. mini 网络层链：y = ReLU(trunc(x·W)) 对拍明文链 ----
void test_mini_layer_chain() {
  constexpr std::uint32_t m = 4, k = 8, n = 6;
  const unsigned s = 14;
  auto prg = make_test_prg(0xC0);
  // 定点 x/W（20-bit/14-bit 幅值：x·W/2^s < 2^20·2^14·8/2^14 = 2^23——链 headroom 充裕）。
  std::vector<std::int64_t> x(static_cast<std::size_t>(m) * k);
  std::vector<std::int64_t> w(static_cast<std::size_t>(k) * n);
  std::vector<std::uint64_t> words(64);
  prg.fill(words.data(), 64);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::uint64_t mag = words[i % 64] >> 44;  // 20-bit
    x[i] = (words[i % 64] & 1) ? -static_cast<std::int64_t>(mag)
                               : static_cast<std::int64_t>(mag);
  }
  for (std::size_t i = 0; i < w.size(); ++i) {
    const std::uint64_t mag = words[(i + 31) % 64] >> 50;  // 14-bit
    w[i] = (words[(i + 31) % 64] & 2) ? -static_cast<std::int64_t>(mag)
                                       : static_cast<std::int64_t>(mag);
  }

  // 明文链 oracle：p = x·W（int128）；t = floor(p/2^s)（算术右移——负数向下）；
  // y = max(t, 0)。
  const std::vector<std::int64_t> p = plain_matmul(x, w, m, k, n);
  const std::size_t mn = p.size();
  std::vector<std::int64_t> expect(mn);
  for (std::size_t i = 0; i < mn; ++i) {
    const std::int64_t t = p[i] >> s;  // int64 算术右移（测试 oracle；域内无环绕）
    expect[i] = t > 0 ? t : 0;
  }

  // 协议链：SimPair 上 matmul → trunc → relu。
  SimPair sim(s);
  sim.dealer_put_triple_matmul(1, m, k, n);
  // trunc 物料：ρ = 0（受限域含 0——truncation.h 契约的合法域值；对拍正确性
  // 场景（安全语义的均匀 ρ 是 share_test 覆盖面）。
  {
    const MaterialTypeId mt = sharea::share::trunc_material_type(s);
    Shape sh;
    sh.dims[0] = static_cast<std::uint32_t>(mn);
    sh.ndim = 1;
    MaterialHandle h0, h1;
    h0.type = mt;
    h0.shape = sh;
    h0.data.resize(mn, 0);
    h1.type = mt;
    h1.shape = sh;
    h1.data.resize(mn, 0);
    sim.mat0().put(std::move(h0));
    sim.mat1().put(std::move(h1));
  }
  sim.dealer_put_relu(1, mn);

  // x/W 拆分。
  const std::size_t xk = static_cast<std::size_t>(m) * k;
  const std::size_t kn = static_cast<std::size_t>(k) * n;
  std::vector<std::uint64_t> xu(xk), mu_x(xk), wu(kn), mu_w(kn), wm(kn);
  for (std::size_t i = 0; i < xk; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    mu_x[i] = 0xD1B54A32D192ED03ULL * (i + 1);
  }
  prg.fill(wm.data(), kn);
  for (std::size_t i = 0; i < kn; ++i) {
    wu[i] = static_cast<std::uint64_t>(w[i]);
    mu_w[i] = wm[i];
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mu_x.data(), xk);
  auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mu_w.data(), kn);

  SecureMatMul mm({m, k, n}, "ot");
  SecureReLU relu(static_cast<std::uint32_t>(mn), "fss");  // 链上 ReLU：mn 元素
  CHECK(mm.meta() != nullptr);
  CHECK(relu.meta() != nullptr);
  CHECK(mm.offline(sim.ctx0()).is_ok());
  CHECK(mm.offline(sim.ctx1()).is_ok());
  CHECK(relu.offline(sim.ctx0()).is_ok());
  CHECK(relu.offline(sim.ctx1()).is_ok());

  // 链（双方 lambda：matmul → trunc → relu；3 处 Result 解包全手动——
  // SCL_TRY 宏展开的 scl_try_result_ 同名重定义（truncation.cpp 同模式）。
  std::vector<Share> y0, y1;
  auto chain0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    args.push_back(InputArg::from_share(Share(std::move(ws.first))));
    auto pv = mm.online(ctx, std::move(args));
    if (pv.is_err()) {
      return Result<std::vector<Share>>::err(pv.error());
    }
    auto p_share = pv.value()[0].as_z64_plain();
    if (p_share.is_err()) {
      return Result<std::vector<Share>>::err(p_share.error());
    }
    auto t_share =
        sharea::share::trunc_share(p_share.value(), s, ctx.party(), ctx.pool());
    if (t_share.is_err()) {
      return Result<std::vector<Share>>::err(t_share.error());
    }
    std::vector<InputArg> rargs;
    rargs.push_back(InputArg::from_share(Share(std::move(t_share.value()))));
    return relu.online(ctx, std::move(rargs));
  };
  auto chain1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    args.push_back(InputArg::from_share(Share(std::move(ws.second))));
    auto pv = mm.online(ctx, std::move(args));
    if (pv.is_err()) {
      return Result<std::vector<Share>>::err(pv.error());
    }
    auto p_share = pv.value()[0].as_z64_plain();
    if (p_share.is_err()) {
      return Result<std::vector<Share>>::err(p_share.error());
    }
    auto t_share =
        sharea::share::trunc_share(p_share.value(), s, ctx.party(), ctx.pool());
    if (t_share.is_err()) {
      return Result<std::vector<Share>>::err(t_share.error());
    }
    std::vector<InputArg> rargs;
    rargs.push_back(InputArg::from_share(Share(std::move(t_share.value()))));
    return relu.online(ctx, std::move(rargs));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), chain0, chain1);
  CHECK(!y0.empty() && !y1.empty());
  for (std::size_t i = 0; i < mn; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t got = y0[0][i] + y1[0][i];
    CHECK(got == static_cast<std::uint64_t>(expect[i]));
  }
}

// ---- 5. triple 物料不足错误路径 ----
void test_material_shortage() {
  SimPair sim(14);  // 不放任何物料
  SecureMatMul mm({2, 2, 2}, "ot");
  CHECK(mm.meta() != nullptr);
  CHECK(mm.offline(sim.ctx0()).is_ok());  // 延迟语义：offline 不检库存

  std::vector<std::uint64_t> xu(4, 100), mask(4, 7), wu(4, 3), msk(4, 9);
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), 4);
  auto ws = sharea::split_secret<Z64, Plain>(wu.data(), msk.data(), 4);

  // 单方直接调用（不经 run_pair——双线程两侧都会 shortage，本用例只验 P0 侧
  // 错误码；acquire 在本地交换前——单方调用无死锁）。
  std::vector<InputArg> args;
  args.push_back(InputArg::from_share(Share(std::move(xs.first))));
  args.push_back(InputArg::from_share(Share(std::move(ws.first))));
  auto r = mm.online(sim.ctx0(), std::move(args));
  CHECK(r.is_err());
  CHECK(r.error().code == SclErrorCode::kMaterialShortage);
}

// ---- 6. 定点 headroom 断言 ----
void test_fixed_point_headroom() {
  const unsigned s = 14;
  const double vals[3] = {-123.456, 0.0, 789.125};
  auto enc = sharea::share::encode(std::span<const double>(vals, 3), s);
  CHECK(enc.is_ok());
  auto back = sharea::share::decode(std::span<const std::int64_t>(enc.value()), s);
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK(std::fabs(back[i] - vals[i]) < std::ldexp(1.0, -static_cast<int>(s)));
  }
  const double big[1] = {1e18};  // 1e18·2^14 > 2^62：超域拒绝
  CHECK(sharea::share::encode(std::span<const double>(big, 1), s).is_err());
}

// ---- 7. matmul-he 组（M2-6.3-2/3 追加；不重构上方已验证部分）----
// 覆盖：注册表登记；SimPair 双方 matmul-he（W server LocalPlain）vs 明文
// 对拍 exact-match（正值/负值混合）；W kShare 拒绝（契约收紧——审计修复
// 的回归锚）；x 份额超值域拒绝；定点链（matmul-he → trunc → 与 ot 链同一
// 定点语义对拍）。
namespace {

bool run_matmul_he(const std::vector<std::int64_t>& x,
                   const std::vector<std::int64_t>& w, std::uint32_t m, std::uint32_t k,
                   std::uint32_t n, std::vector<std::uint64_t>* y_revealed) {
  const unsigned scale = 14;
  SimPair sim(scale);

  // x 份额拆分（有界 mask——he 后端值域契约：|份额元素| < 2^20）。
  auto prg = make_test_prg(0xE0);
  const std::size_t xk = static_cast<std::size_t>(m) * k;
  const std::size_t kn = static_cast<std::size_t>(k) * n;
  std::vector<std::uint64_t> xu(xk), mask_x(xk), words(xk);
  for (std::size_t i = 0; i < xk; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
  }
  prg.fill(words.data(), xk);
  for (std::size_t i = 0; i < xk; ++i) {
    mask_x[i] = words[i] >> 44;  // 20-bit 幅度（有界 mask 域）
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask_x.data(), xk);

  SecureMatMul mm({m, k, n}, "he");
  if (mm.meta() == nullptr) {
    return false;
  }
  // offline 双侧并发（双线程：server recv 公钥+种子 / client keygen+send——
  // 通信序对称，无死锁；串行调用会死锁在阻塞 SimChannel recv）。
  auto off0 = [&](PartyCtx& ctx) -> Status { return mm.offline(ctx); };
  auto off1 = [&](PartyCtx& ctx) -> Status { return mm.offline(ctx); };
  sharea::test::sim::run_pair(sim.ctx0(), sim.ctx1(), off0, off1);

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    // W：server LocalPlain（he 后端契约——W kShare 不支持）。
    args.push_back(InputArg::from_plain(InputKind::kLocalPlain,
                                        reinterpret_cast<const std::uint64_t*>(w.data()), kn));
    return mm.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    // client 侧 W 占位（he 契约：client 不消费 W——指针仅占位非空）。
    std::vector<std::uint64_t> w_zero(kn, 0);
    args.push_back(InputArg::from_plain(InputKind::kLocalPlain, w_zero.data(), kn));
    return mm.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != static_cast<std::size_t>(m) * n) {
    return false;
  }
  y_revealed->resize(y0[0].size());
  for (std::size_t i = 0; i < y0[0].size(); ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    (*y_revealed)[i] = y0[0][i] + y1[0][i];
  }
  return true;
}

void test_matmul_he_against_plaintext() {
  constexpr std::uint32_t m = 4, k = 8, n = 6;
  auto prg = make_test_prg(0xE1);
  // 值域契约：|x|、|W| < 2^20（20-bit 幅值）。
  std::vector<std::int64_t> x(static_cast<std::size_t>(m) * k);
  std::vector<std::int64_t> w(static_cast<std::size_t>(k) * n);
  std::vector<std::uint64_t> words(64);
  prg.fill(words.data(), 64);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::uint64_t mag = words[i % 64] >> 44;  // 20-bit
    x[i] = (words[i % 64] & 1) ? -static_cast<std::int64_t>(mag)
                               : static_cast<std::int64_t>(mag);
  }
  for (std::size_t i = 0; i < w.size(); ++i) {
    const std::uint64_t mag = words[(i + 41) % 64] >> 44;
    w[i] = ((words[(i + 41) % 64] & 2) != 0) ? -static_cast<std::int64_t>(mag)
                                             : static_cast<std::int64_t>(mag);
  }
  const std::vector<std::int64_t> expect = plain_matmul(x, w, m, k, n);

  std::vector<std::uint64_t> y_rev;
  CHECK(run_matmul_he(x, w, m, k, n, &y_rev));
  for (std::size_t i = 0; i < expect.size(); ++i) {
    CHECK(y_rev[i] == static_cast<std::uint64_t>(expect[i]));
  }
}

void test_matmul_he_rejects() {
  // W kShare 拒绝（契约收紧回归锚——审计修复）。server 单方调用：W kShare
  // 在通信前拒绝（输入展开先于行密文 recv 循环——无阻塞/死锁）。
  {
    SimPair sim(14);
    SecureMatMul mm({2, 2, 2}, "he");  // K=2 → Tp=43 → N=16384
    CHECK(mm.meta() != nullptr);
    auto off0 = [&](PartyCtx& ctx) -> Status { return mm.offline(ctx); };
    auto off1 = [&](PartyCtx& ctx) -> Status { return mm.offline(ctx); };
    sharea::test::sim::run_pair(sim.ctx0(), sim.ctx1(), off0, off1);

    std::vector<std::uint64_t> xv(4, 3), mask(4, 1);
    auto xs = sharea::split_secret<Z64, Plain>(xv.data(), mask.data(), 4);
    std::vector<std::uint64_t> wv(4, 5), wm(4, 2);
    auto ws = sharea::split_secret<Z64, Plain>(wv.data(), wm.data(), 4);
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    args.push_back(InputArg::from_share(Share(std::move(ws.first))));
    auto r = mm.online(sim.ctx0(), std::move(args));
    CHECK(r.is_err());
    CHECK(r.error().code == SclErrorCode::kUnsupported);
  }
  // x 份额超值域拒绝（server 单方：加密前拒绝——无通信，安全）。
  {
    SimPair sim(14);
    SecureMatMul mm({1, 2, 2}, "he");  // K=2 → Tp=43 → N=16384
    CHECK(mm.meta() != nullptr);
    auto off0 = [&](PartyCtx& ctx) -> Status { return mm.offline(ctx); };
    auto off1 = [&](PartyCtx& ctx) -> Status { return mm.offline(ctx); };
    sharea::test::sim::run_pair(sim.ctx0(), sim.ctx1(), off0, off1);

    // x 份额超值域：大值 xv + 大值 mask → server 份额 = xv+mask（>kValLimit）。
    std::vector<std::uint64_t> xv(2, (std::uint64_t(1) << 22)), mask(2, (std::uint64_t(1) << 22));
    auto xs = sharea::split_secret<Z64, Plain>(xv.data(), mask.data(), 2);
    std::vector<std::uint64_t> w_zero(4, 0);
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));  // server share
    args.push_back(InputArg::from_plain(InputKind::kLocalPlain, w_zero.data(), 4));
    auto r = mm.online(sim.ctx0(), std::move(args));
    CHECK(r.is_err());
    CHECK(r.error().code == SclErrorCode::kInvalidArgument);
  }
}

void test_matmul_he_fixed_point_chain() {
  // 定点链（与 test_mini_layer_chain 同型、he 后端）：y = trunc(x·W)（定点 s=14）
  // ——对拍明文链（int64 oracle + 算术右移）。matmul-he 输出 = x·W 原环积份额
  // （与 matmul_ot 同定点语义）——trunc_share 截断。
  constexpr std::uint32_t m = 2, k = 4, n = 3;
  const unsigned s = 14;
  auto prg = make_test_prg(0xE2);
  std::vector<std::int64_t> x(static_cast<std::size_t>(m) * k);
  std::vector<std::int64_t> w(static_cast<std::size_t>(k) * n);
  std::vector<std::uint64_t> words(32);
  prg.fill(words.data(), 32);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::uint64_t mag = words[i % 32] >> 44;  // 20-bit（值域域内）
    x[i] = (words[i % 32] & 1) ? -static_cast<std::int64_t>(mag)
                               : static_cast<std::int64_t>(mag);
  }
  for (std::size_t i = 0; i < w.size(); ++i) {
    const std::uint64_t mag = words[(i + 19) % 32] >> 46;  // 18-bit
    w[i] = ((words[(i + 19) % 32] & 2) != 0) ? -static_cast<std::int64_t>(mag)
                                             : static_cast<std::int64_t>(mag);
  }
  // 明文链 oracle：p = x·W；t = p >> s（算术右移——负数向下）。
  const std::vector<std::int64_t> p = plain_matmul(x, w, m, k, n);
  std::vector<std::int64_t> expect(p.size());
  for (std::size_t i = 0; i < p.size(); ++i) {
    expect[i] = p[i] >> s;
  }

  SimPair sim(s);
  SecureMatMul mm({m, k, n}, "he");
  CHECK(mm.meta() != nullptr);
  auto off0 = [&](PartyCtx& ctx) -> Status { return mm.offline(ctx); };
  auto off1 = [&](PartyCtx& ctx) -> Status { return mm.offline(ctx); };
  sharea::test::sim::run_pair(sim.ctx0(), sim.ctx1(), off0, off1);

  // trunc 物料（ρ = 0 受限域——对拍正确性场景，同 test_mini_layer_chain 注记）。
  {
    const MaterialTypeId mt = sharea::share::trunc_material_type(s);
    Shape sh;
    sh.dims[0] = static_cast<std::uint32_t>(p.size());
    sh.ndim = 1;
    MaterialHandle h0, h1;
    h0.type = mt;
    h0.shape = sh;
    h0.data.resize(p.size(), 0);
    h1.type = mt;
    h1.shape = sh;
    h1.data.resize(p.size(), 0);
    sim.mat0().put(std::move(h0));
    sim.mat1().put(std::move(h1));
  }

  // x 有界份额拆分（值域契约 mask < 2^20）。
  const std::size_t xk = static_cast<std::size_t>(m) * k;
  std::vector<std::uint64_t> xu(xk), mu_x(xk), wm_words(xk);
  for (std::size_t i = 0; i < xk; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
  }
  prg.fill(wm_words.data(), xk);
  for (std::size_t i = 0; i < xk; ++i) {
    mu_x[i] = wm_words[i] >> 44;  // 20-bit 有界 mask
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mu_x.data(), xk);

  std::vector<Share> y0, y1;
  auto chain0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    args.push_back(InputArg::from_plain(
        InputKind::kLocalPlain, reinterpret_cast<const std::uint64_t*>(w.data()),
        static_cast<std::size_t>(k) * n));
    auto pv = mm.online(ctx, std::move(args));
    if (pv.is_err()) {
      return Result<std::vector<Share>>::err(pv.error());
    }
    auto p_share = pv.value()[0].as_z64_plain();
    if (p_share.is_err()) {
      return Result<std::vector<Share>>::err(p_share.error());
    }
    auto t_share =
        sharea::share::trunc_share(p_share.value(), s, ctx.party(), ctx.pool());
    if (t_share.is_err()) {
      return Result<std::vector<Share>>::err(t_share.error());
    }
    std::vector<Share> out;
    out.push_back(Share(std::move(t_share.value())));
    return Result<std::vector<Share>>::ok(std::move(out));
  };
  auto chain1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    std::vector<std::uint64_t> w_zero(static_cast<std::size_t>(k) * n, 0);
    args.push_back(InputArg::from_plain(
        InputKind::kLocalPlain, w_zero.data(), static_cast<std::size_t>(k) * n));
    auto pv = mm.online(ctx, std::move(args));
    if (pv.is_err()) {
      return Result<std::vector<Share>>::err(pv.error());
    }
    auto p_share = pv.value()[0].as_z64_plain();
    if (p_share.is_err()) {
      return Result<std::vector<Share>>::err(p_share.error());
    }
    auto t_share =
        sharea::share::trunc_share(p_share.value(), s, ctx.party(), ctx.pool());
    if (t_share.is_err()) {
      return Result<std::vector<Share>>::err(t_share.error());
    }
    std::vector<Share> out;
    out.push_back(Share(std::move(t_share.value())));
    return Result<std::vector<Share>>::ok(std::move(out));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), chain0, chain1);
  CHECK(!y0.empty() && !y1.empty());
  for (std::size_t i = 0; i < p.size(); ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    const std::uint64_t got = y0[0][i] + y1[0][i];
    CHECK(got == static_cast<std::uint64_t>(expect[i]));
  }
}

}  // namespace

}  // namespace（matmul-he 组 + 上方原 ops_test 用例；main 在全局）

// ============ relu-gc 组（M2-6.3-5；追加不重构）============
// 独立 namespace（与上方 matmul-he 组同模式——追加新后端测试不重构既有）。
namespace {

// 链接锚：拉入 relu_gc.cpp 的自注册对象（SCL_REGISTER_BACKEND 所在 TU）。
[[maybe_unused]] const volatile bool scl_tu_anchor_relu_gc = [] {
  sharea::ops::backends::ReluGcBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

// run_relu_gc：与 run_relu 同结构（fss→gc 后端，dealer_put_relu_gc 入池）。
bool run_relu_gc(const std::vector<std::int64_t>& x_in,
                 std::vector<std::uint64_t>* y_revealed) {
  const unsigned scale = 14;
  const std::size_t ne = x_in.size();
  SimPair sim(scale);
  sim.dealer_put_relu_gc(1, ne);

  std::vector<std::uint64_t> xu(ne), mask(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    xu[i] = static_cast<std::uint64_t>(x_in[i]);
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);

  SecureReLU relu(static_cast<std::uint32_t>(ne), "gc");
  if (relu.meta() == nullptr) {
    return false;
  }
  if (relu.offline(sim.ctx0()).is_err() || relu.offline(sim.ctx1()).is_err()) {
    return false;
  }

  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    return relu.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    return relu.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() || y0[0].size() != ne) {
    return false;
  }
  y_revealed->resize(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    (*y_revealed)[i] = y0[0][i] + y1[0][i];
  }
  return true;
}

void test_relu_gc_against_plaintext() {
  const std::int64_t s = std::int64_t(1) << 14;
  // 负/零/正/±1 ulp/大幅值（headroom 域内）边界。
  const std::vector<std::int64_t> x = {
      -1000 * s, -1, -s, 0,  1,          s,           1000 * s,
      -(std::int64_t(1) << 40), std::int64_t(1) << 40,
      -(std::int64_t(1) << 46), std::int64_t(1) << 46,
      -7,        7,
  };
  std::vector<std::uint64_t> y;
  CHECK(run_relu_gc(x, &y));
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::int64_t expect = x[i] > 0 ? x[i] : 0;
    if (y[i] != static_cast<std::uint64_t>(expect)) {
      std::fprintf(stderr, "ops_test: relu-gc mismatch i=%zu x=%lld y=%llu expect=%lld\n",
                   i, (long long)x[i], (unsigned long long)y[i], (long long)expect);
    }
    CHECK(y[i] == static_cast<std::uint64_t>(expect));
  }

  // PBT：20 轮 × 8 元素（d=64 GC 比较较慢——每元素 2 次 compare_joint，
  // 每次 ~448 门 × 4 AES 块 = 1792 AES 加密；20×8×2 = 320 次 compare_joint
  // ≈ 57 万 AES——软件 AES 下约 10-30 秒，可接受；NCS 实测校准）。
  auto prg = make_test_prg(0xB2);
  const std::size_t ne = 8;
  std::vector<std::int64_t> xp(ne);
  std::vector<std::uint64_t> words(ne);
  for (int iter = 0; iter < 20; ++iter) {
    prg.fill(words.data(), ne);
    for (std::size_t i = 0; i < ne; ++i) {
      const std::uint64_t mag = words[i] >> 17;  // 47-bit 幅值
      xp[i] = (words[i] & 1) ? -static_cast<std::int64_t>(mag)
                             : static_cast<std::int64_t>(mag);
    }
    std::vector<std::uint64_t> yr;
    CHECK(run_relu_gc(xp, &yr));
    for (std::size_t i = 0; i < ne; ++i) {
      const std::int64_t expect = xp[i] > 0 ? xp[i] : 0;
      CHECK(yr[i] == static_cast<std::uint64_t>(expect));
    }
  }
}

}  // namespace（relu-gc 组）

int main() {
  test_registry_integration();
  test_matmul_against_plaintext();
  test_matmul_silent_triple_against_plaintext();
  test_relu_against_plaintext();
  test_mini_layer_chain();
  test_material_shortage();
  test_fixed_point_headroom();
  test_matmul_he_against_plaintext();
  test_matmul_he_rejects();
  test_matmul_he_fixed_point_chain();
  test_relu_gc_against_plaintext();
  if (g_failures == 0) {
    std::printf("ops_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("ops_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
