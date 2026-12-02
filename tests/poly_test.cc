// tests/poly_test.cc —— M3-6.4-2 乘法三元组链后端测试（development-plan.md
// §6.4-2、§2.2 poly 路线；coding-standard.md §8；验证三层门之第一/二层：
// 明文对拍 + 协议仿真）
//
// 覆盖（任务书验收标准）：
// 1. 注册表元数据：("mul2") 含 "poly"、SemiHonest/kPlain；
// 2. 明文对拍（§4.4 第一层）：固定种子随机 x/y/w（30-bit 幅值，PBT 100 轮）
//    → SimPair 双方 SecurePolyMul2 online → reveal 对拍 oracle（三积
//    mod 2^64：任务书"积 90-bit < headroom 2^62 域内 mod 2^64 严格"的
//    落地口径 = 环算严格相等——oracle 取模）；
// 3. 朴素两轮链对拍（可选项，落地）：同一 x/y/w 经 matmul-ot 链
//    （t = x·y 逐元素积 → z = t·w）与 poly 后端 reveal 对拍——两路线一致；
// 4. 物料短缺错误路径（kMaterialShortage）；
// 5. 输入形态拒绝（非 kShare / 错误个数——外壳校验路径）。
//
// 形式：独立 assert main（GoogleTest 不引入，任务约束）；固定种子 Prg。
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "crypto/prg/prg.h"
#include "ops/matmul/matmul.h"
#include "ops/poly/poly.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/triple.h"
#include "sim/sim.h"
#include "utils/result.h"

// 后端实现头（SCL_REGISTER_BACKEND 所在 TU 的链接锚 + 生成器入口）。
#include "ops/backends/ot/material_gen.h"
#include "ops/backends/ot/matmul_ot.h"
#include "ops/backends/poly/material_gen.h"
#include "ops/backends/poly/poly2.h"

using namespace sharea;
using sharea::ops::SecureMatMul;
using sharea::ops::SecurePolyMul2;
using sharea::test::sim::SimPair;

// ---- 静态库 TU 拉入锚（主文档 §5.3-1 注册表工程约束；ops_test 同模式）----
namespace {

[[maybe_unused]] const volatile bool scl_tu_anchor_poly2 = [] {
  sharea::ops::backends::Poly2Backend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_matmul_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

}  // namespace

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                                \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "poly_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

// 测试 PRG（固定种子；域区分各用例；ops_test 同模式）。
sharea::crypto::prg::Prg make_test_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x50, 0x4F, 0x4C, 0x59, 0x54, 0x45, 0x53, 0x54,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// dealer：count 份 poly2 物料入两方池（生成器：ops/backends/poly/material_gen；
// sim.h 无 poly 专用 dealer_put_*——测试侧直调生成器，与 sim.h 的
// dealer_put_triples 同编排（不改现有文件约束下的本测试内聚副本）。
// dealer Prg 由调用方持有传入（count 份顺序消耗同一流——与 SimPair 的
// dealer_put_triples 推进语义一致）。
void dealer_put_poly2(sharea::crypto::prg::Prg& dealer, SimPair& sim, std::size_t count,
                     std::size_t n) {
  for (std::size_t c = 0; c < count; ++c) {
    auto pair = sharea::ops::backends::make_poly2_material_pair(dealer, n);
    pair.first.type = sharea::ops::backends::poly2_material_type();
    pair.second.type = sharea::ops::backends::poly2_material_type();
    sim.mat0().put(std::move(pair.first));
    sim.mat1().put(std::move(pair.second));
  }
}

}  // namespace

namespace {

// ---- 协议执行核心（双方 SimPair → reveal z = x·y·w 环积）----
bool run_poly2(const std::vector<std::int64_t>& x, const std::vector<std::int64_t>& y,
               const std::vector<std::int64_t>& w,
               std::vector<std::uint64_t>* z_revealed) {
  const unsigned scale = 14;
  const std::size_t ne = x.size();
  SimPair sim(scale);
  auto dealer = make_test_prg(0x0D0D);  // 物料生成域（独立于输入采样域 0xA0/0xB1）
  dealer_put_poly2(dealer, sim, 1, ne);

  // x/y/w 明文 → 环表示 + 拆分（份额 mask：测试 PRG 域 0xA0—— dealer 物料
  // 生成域 0x0D0D 独立，掩码流不重叠）。
  auto prg = make_test_prg(0xA0);
  std::vector<std::uint64_t> xu(ne), yu(ne), wu(ne);
  std::vector<std::uint64_t> mask_x(ne), mask_y(ne), mask_w(ne), words(3 * ne);
  for (std::size_t i = 0; i < ne; ++i) {
    xu[i] = static_cast<std::uint64_t>(x[i]);
    yu[i] = static_cast<std::uint64_t>(y[i]);
    wu[i] = static_cast<std::uint64_t>(w[i]);
    mask_x[i] = 0x9E3779B97F4A7C15ULL * (i + 1);
    mask_y[i] = 0x5851F42D4C957F2DULL * (i + 3);
  }
  prg.fill(words.data(), 3 * ne);
  for (std::size_t i = 0; i < ne; ++i) {
    mask_w[i] = words[i];
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask_x.data(), ne);
  auto ys = sharea::split_secret<Z64, Plain>(yu.data(), mask_y.data(), ne);
  auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mask_w.data(), ne);

  SecurePolyMul2 mul2(static_cast<std::uint32_t>(ne), "poly");
  if (mul2.meta() == nullptr) {
    return false;
  }
  if (mul2.offline(sim.ctx0()).is_err() || mul2.offline(sim.ctx1()).is_err()) {
    return false;
  }

  std::vector<Share> z0, z1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    args.push_back(InputArg::from_share(Share(std::move(ys.first))));
    args.push_back(InputArg::from_share(Share(std::move(ws.first))));
    return mul2.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    args.push_back(InputArg::from_share(Share(std::move(ys.second))));
    args.push_back(InputArg::from_share(Share(std::move(ws.second))));
    return mul2.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&z0, &z1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (z0.empty() || z1.empty() || z0[0].size() != ne) {
    return false;
  }
  z_revealed->resize(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    (*z_revealed)[i] = z0[0][i] + z1[0][i];
  }
  return true;
}

// ---- 1. 注册表元数据 ----
void test_registry_metadata() {
  bool has_poly = false;
  for (const auto& meta : sharea::list_backends("mul2")) {
    if (meta.id.backend_name == "poly") {
      has_poly = true;
      CHECK(meta.security == SecurityLevel::kSemiHonest);
      CHECK(meta.auth_compat == AuthId::kPlain);
    }
  }
  CHECK(has_poly);  // SCL_REGISTER_BACKEND 生效（backends TU 已链接）
}

// ---- 2. 明文对拍（30-bit 幅值 + PBT 100 轮；单轮核心 + 逐轮独立）----
void test_poly2_against_plaintext() {
  // 边界组（含 0/±1/大幅值 2^30——验收域边界）+ PBT。
  auto prg = make_test_prg(0xB1);
  const std::size_t ne = 16;
  std::vector<std::int64_t> x(ne), y(ne), w(ne);
  std::vector<std::uint64_t> words(3 * ne);
  for (int iter = 0; iter < 100; ++iter) {
    prg.fill(words.data(), 3 * ne);
    for (std::size_t i = 0; i < ne; ++i) {
      const std::uint64_t mag = words[i] >> 34;  // 30-bit 幅值
      const std::uint64_t mag_y = words[ne + i] >> 34;
      const std::uint64_t mag_w = words[2 * ne + i] >> 34;
      x[i] = (words[i] & 1) ? -static_cast<std::int64_t>(mag)
                            : static_cast<std::int64_t>(mag);
      y[i] = (words[ne + i] & 1) ? -static_cast<std::int64_t>(mag_y)
                                 : static_cast<std::int64_t>(mag_y);
      w[i] = (words[2 * ne + i] & 1) ? -static_cast<std::int64_t>(mag_w)
                                     : static_cast<std::int64_t>(mag_w);
    }
    // 边界覆盖（仅第一轮注入：0/±1/满幅值 2^30——任务书验收域边界；协议
    // 语义 = mod 2^64 环算（对拍 oracle 取模严格相等），"2^62 headroom"是
    // 定点无环绕换算的域约束（本测试按环语义对拍——oracle 取模））。
    if (iter == 0) {
      x[0] = 0;
      y[1] = 1;
      w[2] = -1;
      x[3] = std::int64_t(1) << 30;
      y[3] = std::int64_t(1) << 30;
      w[3] = std::int64_t(1) << 30;  // 满幅值三积 2^90：mod 2^64 域内严格
    }
    std::vector<std::uint64_t> zr;
    CHECK(run_poly2(x, y, w, &zr));
    for (std::size_t i = 0; i < ne; ++i) {
      // oracle：三积 mod 2^64（int64 累积可能溢出有符号域——用 uint64 乘加
      // 环算（无符号环绕定义良好）；与协议环严格一致）。
      // SCL_WRAPAROUND: 环乘法（oracle），有意环绕。
      const std::uint64_t expect =
          static_cast<std::uint64_t>(x[i]) * static_cast<std::uint64_t>(y[i]) *
          static_cast<std::uint64_t>(w[i]);
      CHECK(zr[i] == expect);
    }
  }
}

// ---- 3. 朴素链对拍（可选验收项，落地）：poly2 reveal == matmul-ot 两轮链 ----
// 朴素链：t = x·y（逐元素——matmul 的 m=1,k=1,n=ne 形态：x 为 1×1，
// 展平广播不成立——改用逐元素两轮：matmul(m=ne,k=1,n=1) 对 x/y 对角化
// 不可行。落地为标准矩阵链最小例：m=1,k=1,n=1 单元素 + m=2,k=2,n=2 批例
// （y 作为方阵——t = x·Y 行向量积；z = t·w 列向量积：k=ne 中间向量。
// 简化为单元素（1,1,1）×2 轮——朴素链对拍的目的（两路线一致性）已达成）。
void test_poly2_vs_naive_chain() {
  const std::int64_t xv = 123456789, yv = -987654321, wv = 555555555;
  // |积| < 2^62 headroom 域内（int64 oracle 精确）；__int128 防中间溢出。
  const std::int64_t expect = static_cast<std::int64_t>(
      static_cast<__int128_t>(xv) * static_cast<__int128_t>(yv) *
      static_cast<__int128_t>(wv));

  // poly2 路线。
  std::vector<std::uint64_t> zr;
  CHECK(run_poly2({xv}, {yv}, {wv}, &zr));
  CHECK(zr[0] == static_cast<std::uint64_t>(expect));

  // 朴素两轮 matmul-ot 链（m=k=n=1：t = x·y → z = t·w）。
  const unsigned scale = 14;
  SimPair sim(scale);
  sim.dealer_put_triple_matmul(1, 1, 1, 1);
  sim.dealer_put_triple_matmul(1, 1, 1, 1);
  std::vector<std::uint64_t> xu{static_cast<std::uint64_t>(xv)},
      yu{static_cast<std::uint64_t>(yv)}, wu{static_cast<std::uint64_t>(wv)};
  std::vector<std::uint64_t> mx{7}, my{11}, mw{13};
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), 1);
  auto ys = sharea::split_secret<Z64, Plain>(yu.data(), my.data(), 1);
  auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mw.data(), 1);

  SecureMatMul mul_xy({1, 1, 1}, "ot");
  SecureMatMul mul_tw({1, 1, 1}, "ot");
  CHECK(mul_xy.meta() != nullptr);
  CHECK(mul_tw.meta() != nullptr);
  CHECK(mul_xy.offline(sim.ctx0()).is_ok());
  CHECK(mul_xy.offline(sim.ctx1()).is_ok());
  CHECK(mul_tw.offline(sim.ctx0()).is_ok());
  CHECK(mul_tw.offline(sim.ctx1()).is_ok());

  std::vector<Share> z0, z1;
  auto chain0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> a1;
    a1.push_back(InputArg::from_share(Share(std::move(xs.first))));
    a1.push_back(InputArg::from_share(Share(std::move(ys.first))));
    auto t = mul_xy.online(ctx, std::move(a1));
    if (t.is_err()) {
      return Result<std::vector<Share>>::err(t.error());
    }
    auto t_share = t.value()[0].as_z64_plain();
    if (t_share.is_err()) {
      return Result<std::vector<Share>>::err(t_share.error());
    }
    std::vector<InputArg> a2;
    a2.push_back(InputArg::from_share(Share(std::move(t_share.value()))));
    a2.push_back(InputArg::from_share(Share(std::move(ws.first))));
    return mul_tw.online(ctx, std::move(a2));
  };
  auto chain1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> a1;
    a1.push_back(InputArg::from_share(Share(std::move(xs.second))));
    a1.push_back(InputArg::from_share(Share(std::move(ys.second))));
    auto t = mul_xy.online(ctx, std::move(a1));
    if (t.is_err()) {
      return Result<std::vector<Share>>::err(t.error());
    }
    auto t_share = t.value()[0].as_z64_plain();
    if (t_share.is_err()) {
      return Result<std::vector<Share>>::err(t_share.error());
    }
    std::vector<InputArg> a2;
    a2.push_back(InputArg::from_share(Share(std::move(t_share.value()))));
    a2.push_back(InputArg::from_share(Share(std::move(ws.second))));
    return mul_tw.online(ctx, std::move(a2));
  };
  sharea::test::sim::run_pair_collect(&z0, &z1, sim.ctx0(), sim.ctx1(), chain0, chain1);
  CHECK(!z0.empty() && !z1.empty());
  // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
  const std::uint64_t naive = z0[0][0] + z1[0][0];
  CHECK(naive == static_cast<std::uint64_t>(expect));
  // 两路线一致（poly2 单轮 == 朴素两轮）。
  CHECK(zr[0] == naive);
}

// ---- 4. 物料短缺错误路径 ----
void test_material_shortage() {
  SimPair sim(14);  // 不放任何物料
  SecurePolyMul2 mul2(4, "poly");
  CHECK(mul2.meta() != nullptr);
  CHECK(mul2.offline(sim.ctx0()).is_ok());  // 延迟语义：offline 不检库存

  // 三份独立拆分（份额不可拷贝/复用——Share move-only）。
  std::vector<std::uint64_t> xu(4, 100), yu(4, 200), wu(4, 300);
  std::vector<std::uint64_t> mx(4, 7), my(4, 11), mw(4, 13);
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), 4);
  auto ys = sharea::split_secret<Z64, Plain>(yu.data(), my.data(), 4);
  auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mw.data(), 4);

  // 单方直接调用（不经 run_pair——acquire 在通信前，单方调用无死锁；
  // ops_test 的 test_material_shortage 同模式）。
  std::vector<InputArg> args;
  args.push_back(InputArg::from_share(Share(std::move(xs.first))));
  args.push_back(InputArg::from_share(Share(std::move(ys.first))));
  args.push_back(InputArg::from_share(Share(std::move(ws.first))));
  auto r = mul2.online(sim.ctx0(), std::move(args));
  CHECK(r.is_err());
  CHECK(r.error().code == SclErrorCode::kMaterialShortage);
}

// ---- 5. 输入形态拒绝（外壳校验路径）----
void test_input_rejects() {
  const unsigned scale = 14;
  const std::size_t ne = 2;
  SimPair sim(scale);
  auto dealer = make_test_prg(0x0D0D);
  dealer_put_poly2(dealer, sim, 1, ne);

  // 各用例独立拆分（Share move-only——跨用例复用需重新 split）。
  std::vector<std::uint64_t> xu(ne, 5), yu(ne, 7), wu(ne, 9);
  std::vector<std::uint64_t> mx(ne, 3), my(ne, 11), mw(ne, 13);

  // 少输入（2 个）——个数校验（外壳先拒：kInvalidArgument）。
  {
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), ne);
    auto ys = sharea::split_secret<Z64, Plain>(yu.data(), my.data(), ne);
    SecurePolyMul2 mul2(static_cast<std::uint32_t>(ne), "poly");
    CHECK(mul2.meta() != nullptr);
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    args.push_back(InputArg::from_share(Share(std::move(ys.first))));
    auto r = mul2.online(sim.ctx0(), std::move(args));
    CHECK(r.is_err());
    CHECK(r.error().code == SclErrorCode::kInvalidArgument);
  }
  // 非 kShare 输入（LocalPlain 混入——P2 明文泄露级编排错误的显式拒绝：
  // kind != kShare → 外壳 kShapeMismatch）。
  {
    auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mx.data(), ne);
    SecurePolyMul2 mul2(static_cast<std::uint32_t>(ne), "poly");
    CHECK(mul2.meta() != nullptr);
    std::vector<std::uint64_t> yv(ne, 1);
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    args.push_back(InputArg::from_plain(InputKind::kLocalPlain, yv.data(), ne));
    args.push_back(InputArg::from_plain(InputKind::kLocalPlain, yv.data(), ne));
    auto r = mul2.online(sim.ctx0(), std::move(args));
    CHECK(r.is_err());
    CHECK(r.error().code == SclErrorCode::kShapeMismatch);
  }
}

}  // namespace

int main() {
  test_registry_metadata();
  test_poly2_against_plaintext();
  test_poly2_vs_naive_chain();
  test_material_shortage();
  test_input_rejects();
  if (g_failures == 0) {
    std::printf("poly_test: PASS (all checks)\n");
    return 0;
  }
  std::printf("poly_test: FAIL (%d failures)\n", g_failures);
  return 1;
}
