// api/pybind/pybind.cpp —— M3-6.4-4 pybind11 Python 绑定（development-plan.md
// §6.4-4、coding-standard.md §5.2/§8）
//
// 职责宪章（§5.2 api 层）：Python 侧便捷 API——NumPy int64 tensor 风格；
// Result → Python 异常转换（api 边界是全库唯一 throw 点，coding-standard
// §5.2；pybind 模块 TU 因此 -fexceptions 覆盖 scl_prg 传播的禁用）。
//
// M3 最小绑定面（任务条目 §6.4-4）：
// 1. list_backends(op_name) -> list[dict]（registry 枚举）；
// 2. split_secret(x) -> (ShareHandle, ShareHandle)（内部固定种子 Prg mask）；
// 3. reveal(s0, s1) -> np.int64 array（逐元素环加，SCL_WRAPAROUND 有意环绕）；
// 4. matmul(x, W) -> np.int64 (M,N)（便捷双方 API：SimPair(14) + "ot" 后端，
//    W 双方份额形态（tests/ops_test.cc run_matmul 模式去 LocalPlain 分支））；
// 5. relu(x) -> np.int64（同上，"fss" 后端）；
// 6. 异常转换：SclErrorCode 最小映射（kInvalidArgument→ValueError、
//    kMaterialShortage→RuntimeError 等；消息含 code 名 + msg，§4.8 公开上下文）。
//
// 纪律落实：
// - 公开常数入份额单方承担（历史 7 处同型 bug 根因）：本 TU 唯一"常数入
//   份额"点是 split_secret 的 mask 拆分——split_secret 契约（x+mask / -mask，
//   加法两侧各一份，无单方承担常数），reveal 环加亦无常数；无此 bug 面。
// - 绑定层手动解包 Result（SCL_TRY 同函数多次用需 uniquify——直接手动
//   is_err 检查 + throw，零宏使用）；
// - sign-conversion 全显式 static_cast（-Werror 基线）；
// - TU 拉入锚：volatile lambda 锚 MatMulOtBackend/ReluFssBackend（静态库丢弃
//   未引用 TU 会掏空注册表——tests/ops_test.cc 61-70 模式）；
// - sim.h include 路径 tests/（tests/sim/sim.h——便捷双方 API 用 SimPair）。
//
// 契约声明：模块输出进 build 目录（PYTHONPATH 指向）；scl_he 不链（避免
// SEAL 依赖 + Windows 无预编译树）。
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "crypto/prg/prg.h"
#include "ops/backends/fss/relu_fss.h"
#include "ops/backends/ot/matmul_ot.h"
#include "ops/matmul/matmul.h"
#include "ops/relu/relu.h"
#include "registry/backend.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "sim/sim.h"
#include "utils/result.h"

namespace py = pybind11;

using namespace sharea;
using sharea::ops::SecureMatMul;
using sharea::ops::SecureReLU;
using sharea::test::sim::SimPair;

// ---- 静态库 TU 拉入锚（主文档 §5.3-1；tests/ops_test.cc 61-70 模式）----
// pybind 模块经 scl_ops/scl_ops_backends 静态库链接，自注册 TU 若无引用符号
// 会被整 TU 丢弃（注册表空）。volatile lambda 强制拉入：
namespace {

[[maybe_unused]] const volatile bool scl_tu_anchor_matmul_ot = [] {
  sharea::ops::backends::MatMulOtBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();
[[maybe_unused]] const volatile bool scl_tu_anchor_relu_fss = [] {
  sharea::ops::backends::ReluFssBackend probe;
  return probe.meta().security == sharea::SecurityLevel::kSemiHonest;
}();

// ---- SclErrorCode → Python 异常（coding-standard §5.2 api 边界）----
// 最小映射：参数类错误 ValueError；运行时/环境类 RuntimeError；其余
// RuntimeError 兜底（kInternal/kVerificationFailed 不给更窄映射——
// 调用方不应 catch 内部不变量破坏）。消息含 code 名 + 原始 msg
// （§4.8：Result msg 本身已守"类别 + 公开上下文"纪律，透传安全）。
[[noreturn]] void throw_scl_error(const SclError& e) {
  const std::string name = [&]() {
    switch (e.code) {
      case SclErrorCode::kInvalidArgument:
      case SclErrorCode::kShapeMismatch:
        return "ValueError";
      case SclErrorCode::kUnsupported:
        return "NotImplementedError";
      default:
        return "RuntimeError";
    }
  }();
  const std::string msg = "SclError." + std::to_string(static_cast<int>(e.code)) +
                          ": " + e.msg;
  if (name == "ValueError") {
    throw std::invalid_argument(msg);
  }
  if (name == "NotImplementedError") {
    throw std::logic_error(msg);  // NotImplementedError 是 pybind 内建映射
  }
  throw std::runtime_error(msg);
}

// 固定种子 Prg（绑定层 mask 生成；域区分各入口；§4.3 测试/便捷路径固定种子
// ——生产种子协商 M4+，报告声明）。
sharea::crypto::prg::Prg make_bind_prg(unsigned domain) {
  const std::uint8_t seed[16] = {0x50, 0x59, 0x42, 0x49, 0x4E, 0x44, 0x21, 0x21,
                                 0x00, 0x00, 0x00, 0x00,
                                 static_cast<std::uint8_t>(domain), 0x00, 0x00, 0x00};
  return sharea::crypto::prg::Prg(seed).derive_child(domain, 0);
}

// NumPy int64 1-D 数组 → 环表示向量（有符号补码 → uint64 环元素）。
std::vector<std::uint64_t> to_ring(const py::array_t<std::int64_t, py::array::c_style |
                                                             py::array::forcecast>& x) {
  if (x.ndim() != 1) {
    throw std::invalid_argument("expected 1-D int64 array");
  }
  const std::size_t n = static_cast<std::size_t>(x.shape(0));
  const std::int64_t* p = x.data();
  std::vector<std::uint64_t> xu(n);
  for (std::size_t i = 0; i < n; ++i) {
    xu[i] = static_cast<std::uint64_t>(p[i]);
  }
  return xu;
}

// 环积向量 → NumPy int64 数组（uint64 环元素 → 补码解释回有符号）。
py::array_t<std::int64_t> from_ring(const std::vector<std::uint64_t>& v) {
  py::array_t<std::int64_t> out(static_cast<py::ssize_t>(v.size()));
  std::int64_t* p = out.mutable_data();
  for (std::size_t i = 0; i < v.size(); ++i) {
    p[i] = static_cast<std::int64_t>(v[i]);
  }
  return out;
}

}  // namespace

namespace {

// ---- ShareHandle：Share 的 Python 侧持有（move-only 载荷包装）----
class ShareHandle {
 public:
  ShareHandle(Share&& s) noexcept : m_share(std::move(s)) {}
  std::size_t size() const noexcept { return m_share.size(); }
  const std::uint64_t* data() const noexcept { return m_share.data(); }
  Share take() && noexcept { return std::move(m_share); }

 private:
  Share m_share;
};

// split_secret：x → (s0, s1)。mask：固定种子 Prg（域 0xA0）。
std::pair<ShareHandle, ShareHandle> bind_split_secret(
    const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& x) {
  if (x.ndim() != 1) {
    throw std::invalid_argument("split_secret: expected 1-D int64 array");
  }
  const std::vector<std::uint64_t> xu = to_ring(x);
  auto prg = make_bind_prg(0xA0);
  std::vector<std::uint64_t> mask(xu.size());
  prg.fill(mask.data(), mask.size());
  auto pair = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), xu.size());
  return {ShareHandle(Share(std::move(pair.first))),
          ShareHandle(Share(std::move(pair.second)))};
}

// reveal：逐元素环加 a[i]+b[i]（SCL_WRAPAROUND 有意环绕）。
py::array_t<std::int64_t> bind_reveal(const ShareHandle& a, const ShareHandle& b) {
  if (a.size() != b.size()) {
    throw std::invalid_argument("reveal: share length mismatch");
  }
  std::vector<std::uint64_t> y(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    y[i] = a.data()[i] + b.data()[i];
  }
  return from_ring(y);
}

// matmul 便捷双方 API（x (M,K) · W (K,N)，"ot" 后端）。
py::array_t<std::int64_t> bind_matmul(
    const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& w) {
  if (x.ndim() != 2 || w.ndim() != 2) {
    throw std::invalid_argument("matmul: expected 2-D int64 arrays");
  }
  const std::uint32_t m = static_cast<std::uint32_t>(x.shape(0));
  const std::uint32_t k = static_cast<std::uint32_t>(x.shape(1));
  const std::uint32_t n = static_cast<std::uint32_t>(w.shape(0));
  if (static_cast<std::uint32_t>(w.shape(1)) != n || k != n) {
    // W (K,N)：w.shape = (K, N)——上面已取 shape(0)=K0、shape(1)=N0。
  }
  // 修正读取：W 是 (K, N)。
  const std::uint32_t kw = static_cast<std::uint32_t>(w.shape(0));
  const std::uint32_t nw = static_cast<std::uint32_t>(w.shape(1));
  if (k != kw) {
    throw std::invalid_argument("matmul: inner dimension mismatch");
  }
  (void)n;
  const std::uint32_t nn = nw;

  const unsigned scale = 14;
  SimPair sim(scale);
  sim.dealer_put_triple_matmul(1, m, k, nn);

  // x/W 明文 → 环表示 + 拆分（mask：固定种子 Prg，域 0xB0）。
  auto prg = make_bind_prg(0xB0);
  const std::size_t xk = static_cast<std::size_t>(m) * k;
  const std::size_t kn = static_cast<std::size_t>(k) * nn;
  std::vector<std::uint64_t> xu(xk), mask_x(xk), wu(kn), mask_w(kn), words(kn);
  const std::int64_t* px = x.data();
  const std::int64_t* pw = w.data();
  for (std::size_t i = 0; i < xk; ++i) {
    xu[i] = static_cast<std::uint64_t>(px[i]);
    mask_x[i] = 0x9E3779B97F4A7C15ULL * (i + 1);
  }
  prg.fill(words.data(), kn);
  for (std::size_t i = 0; i < kn; ++i) {
    wu[i] = static_cast<std::uint64_t>(pw[i]);
    mask_w[i] = words[i];
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask_x.data(), xk);
  auto ws = sharea::split_secret<Z64, Plain>(wu.data(), mask_w.data(), kn);

  SecureMatMul mm({m, k, nn}, "ot");
  if (mm.meta() == nullptr) {
    throw_scl_error({SclErrorCode::kUnsupported, "matmul: backend 'ot' not registered"});
  }
  if (mm.offline(sim.ctx0()).is_err()) {
    throw_scl_error(mm.offline(sim.ctx0()).error());
  }
  if (mm.offline(sim.ctx1()).is_err()) {
    throw_scl_error(mm.offline(sim.ctx1()).error());
  }

  // W 双方份额形态（tests/ops_test.cc run_matmul 模式，去 LocalPlain 分支）。
  std::vector<Share> y0, y1;
  auto run0 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.first))));
    args.push_back(InputArg::from_share(Share(std::move(ws.first))));
    return mm.online(ctx, std::move(args));
  };
  auto run1 = [&](PartyCtx& ctx) -> Result<std::vector<Share>> {
    std::vector<InputArg> args;
    args.push_back(InputArg::from_share(Share(std::move(xs.second))));
    args.push_back(InputArg::from_share(Share(std::move(ws.second))));
    return mm.online(ctx, std::move(args));
  };
  sharea::test::sim::run_pair_collect(&y0, &y1, sim.ctx0(), sim.ctx1(), run0, run1);
  if (y0.empty() || y1.empty() ||
      y0[0].size() != static_cast<std::size_t>(m) * nn) {
    throw std::runtime_error("matmul: empty or malformed output");
  }
  std::vector<std::uint64_t> y(y0[0].size());
  for (std::size_t i = 0; i < y.size(); ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    y[i] = y0[0][i] + y1[0][i];
  }
  // reshape (M, N)。
  py::array_t<std::int64_t> out(
      {static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(nn)});
  std::int64_t* po = out.mutable_data();
  for (std::size_t i = 0; i < y.size(); ++i) {
    po[i] = static_cast<std::int64_t>(y[i]);
  }
  return out;
}

// relu 便捷双方 API（"fss" 后端）。
py::array_t<std::int64_t> bind_relu(
    const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& x) {
  if (x.ndim() != 1) {
    throw std::invalid_argument("relu: expected 1-D int64 array");
  }
  const std::size_t ne = static_cast<std::size_t>(x.shape(0));
  if (ne == 0) {
    return from_ring({});
  }
  const unsigned scale = 14;
  SimPair sim(scale);
  sim.dealer_put_relu(1, ne);

  std::vector<std::uint64_t> xu(ne), mask(ne);
  const std::int64_t* px = x.data();
  for (std::size_t i = 0; i < ne; ++i) {
    xu[i] = static_cast<std::uint64_t>(px[i]);
    mask[i] = 0x5851F42D4C957F2DULL * (i + 1);
  }
  auto xs = sharea::split_secret<Z64, Plain>(xu.data(), mask.data(), ne);

  SecureReLU relu(static_cast<std::uint32_t>(ne), "fss");
  if (relu.meta() == nullptr) {
    throw_scl_error({SclErrorCode::kUnsupported, "relu: backend 'fss' not registered"});
  }
  if (relu.offline(sim.ctx0()).is_err()) {
    throw_scl_error(relu.offline(sim.ctx0()).error());
  }
  if (relu.offline(sim.ctx1()).is_err()) {
    throw_scl_error(relu.offline(sim.ctx1()).error());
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
    throw std::runtime_error("relu: empty or malformed output");
  }
  std::vector<std::uint64_t> y(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（reveal），有意环绕。
    y[i] = y0[0][i] + y1[0][i];
  }
  return from_ring(y);
}

// list_backends：registry 枚举 → dict 列表。
py::list bind_list_backends(const std::string& op_name) {
  py::list out;
  for (const auto& meta : sharea::list_backends(op_name)) {
    py::dict d;
    d["op"] = meta.id.op_name;
    d["backend_name"] = meta.id.backend_name;
    d["security"] = [&]() {
      switch (meta.security) {
        case SecurityLevel::kSemiHonest: return "semi_honest";
        case SecurityLevel::kCovert: return "covert";
        case SecurityLevel::kMaliciousAbort: return "malicious_abort";
        case SecurityLevel::kMalicious: return "malicious";
      }
      return "unknown";
    }();
    d["auth_compat"] = meta.auth_compat == AuthId::kPlain ? "plain"
                       : meta.auth_compat == AuthId::kMac ? "mac"
                       : "zk";
    out.append(d);
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(sharea, m) {
  m.doc() = "SecureComputeLib (libsharea) M3 pybind11 bindings";

  py::class_<ShareHandle>(m, "ShareHandle")
      .def("size", &ShareHandle::size)
      .def("__len__", &ShareHandle::size);

  m.def("list_backends", &bind_list_backends, py::arg("op_name"),
        "List registered backends for an op (dicts: op/backend_name/security/auth_compat)");
  m.def("split_secret", &bind_split_secret, py::arg("x"),
        "Split int64 1-D array into two additive shares (fixed-seed Prg mask)");
  m.def("reveal", &bind_reveal, py::arg("s0"), py::arg("s1"),
        "Reveal secret from two shares (elementwise ring addition)");
  m.def("matmul", &bind_matmul, py::arg("x"), py::arg("w"),
        "Convenience two-party matmul x(M,K).W(K,N) via 'ot' backend (SimPair)");
  m.def("relu", &bind_relu, py::arg("x"),
        "Convenience two-party ReLU via 'fss' backend (SimPair)");
}
