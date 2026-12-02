// ops/backends/ot/material_gen.cpp —— Beaver 三元组物料生成实现
// （development-plan.md §6.1-7；契约见 share/triple.h；归属决策见 material_gen.h）
#include "ops/backends/ot/material_gen.h"

#include <utility>

#include "ops/backends/ot/embedding_ot.h"  // embedding_rmask_*（Embedding r-mask 物料契约）
#include "share/triple.h"  // triple_shape/triple_matmul_shape（物料契约）

namespace sharea::ops::backends {

namespace {

// 份额化追加（dealer 视角：随机值 -> 两半追加；<v>_0 = mask、<v>_1 = v − mask）。
void share_split_append(sharea::crypto::prg::Prg& prg, const std::uint64_t* v,
                        std::size_t n, SecretVec& out0, SecretVec& out1) {
  SecretVec mask(n);
  prg.fill(mask.data(), n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环减法（份额化），有意环绕（development-plan §2.1）。
    out0.push_back(mask[i]);
    out1.push_back(v[i] - mask[i]);
  }
}

MaterialHandle make_handle(const Shape& shape, SecretVec&& data) {
  MaterialHandle h;
  h.shape = shape;
  h.data = std::move(data);
  return h;
}

}  // namespace

std::pair<MaterialHandle, MaterialHandle> make_triple_pair(
    sharea::crypto::prg::Prg& prg, std::size_t n) {
  // A/B 明文（SecretVec：dealer 视角的随机秘密，出函数前全部份额化）。
  SecretVec a(n), b(n);
  prg.fill(a.data(), n);
  prg.fill(b.data(), n);

  // C = A·B 逐元素（环乘积）。
  SecretVec c(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘法（Beaver C），有意环绕。
    c[i] = a[i] * b[i];
  }

  SecretVec out0, out1;
  out0.reserve(3 * n);
  out1.reserve(3 * n);
  // 布局契约 [A; B; C]（share/triple.h）。
  share_split_append(prg, a.data(), n, out0, out1);
  share_split_append(prg, b.data(), n, out0, out1);
  share_split_append(prg, c.data(), n, out0, out1);

  return {make_handle(sharea::share::triple_shape(n), std::move(out0)),
          make_handle(sharea::share::triple_shape(n), std::move(out1))};
}

// 生成一对 Embedding r-mask 物料份额（M3-6.4-1；契约见 embedding_ot.h/cpp
// 文件头"协议定稿"节——shape=(rows,)，data = <λ>_本方（rows））。
// λ = one-hot(r)，r ∈ [0, rows) 一致随机（**近似均匀采样**：r = prg 采样值
// mod rows——rows < 2^32 时偏差 ≤ 2^-32 量级可忽略；严格均匀需拒绝采样，
// M4+ 收紧声明（头注测试域））。
// dealer 式两半：调用方（sim/部署）分别入两方池；**每份一次性**（λ 重用
// 跨调用联立可解行选择差分——embedding_ot.h 安全前提）。
std::pair<MaterialHandle, MaterialHandle> make_embedding_material_pair(
    sharea::crypto::prg::Prg& prg, std::uint32_t rows) {
  // λ 明文（dealer 秘密：one-hot(r)）。
  SecretVec lambda(rows);
  std::uint64_t raw = 0;
  prg.fill(&raw, 1);
  const std::size_t r = static_cast<std::size_t>(raw % static_cast<std::uint64_t>(rows));
  lambda[r] = 1;

  // 份额化（同 share_split_append 的单段版）。
  SecretVec mask(rows);
  prg.fill(mask.data(), rows);
  SecretVec out0(rows), out1(rows);
  for (std::size_t j = 0; j < rows; ++j) {
    // SCL_WRAPAROUND: 环减法（份额化），有意环绕（development-plan §2.1）。
    out0[j] = mask[j];
    out1[j] = lambda[j] - mask[j];
  }

  return {make_handle(embedding_rmask_shape(rows), std::move(out0)),
          make_handle(embedding_rmask_shape(rows), std::move(out1))};
}

std::pair<MaterialHandle, MaterialHandle> make_triple_matmul(
    sharea::crypto::prg::Prg& prg, std::uint32_t m, std::uint32_t k, std::uint32_t n) {
  const std::size_t mk = static_cast<std::size_t>(m) * k;
  const std::size_t kn = static_cast<std::size_t>(k) * n;
  const std::size_t mn = static_cast<std::size_t>(m) * n;

  // A: M×K、B: K×N 一致随机（dealer 秘密）。
  SecretVec a(mk), b(kn);
  prg.fill(a.data(), mk);
  prg.fill(b.data(), kn);

  // C = A·B（矩阵积，行主序；环运算——dealer 明文域）。
  SecretVec c(mn);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      std::uint64_t acc = 0;
      for (std::size_t t = 0; t < k; ++t) {
        // SCL_WRAPAROUND: 环乘加（矩阵积），有意环绕。
        acc += a[i * k + t] * b[t * n + j];
      }
      c[i * n + j] = acc;
    }
  }

  SecretVec out0, out1;
  out0.reserve(mk + kn + mn);
  out1.reserve(mk + kn + mn);
  share_split_append(prg, a.data(), mk, out0, out1);
  share_split_append(prg, b.data(), kn, out0, out1);
  share_split_append(prg, c.data(), mn, out0, out1);

  return {make_handle(sharea::share::triple_matmul_shape(m, k, n), std::move(out0)),
          make_handle(sharea::share::triple_matmul_shape(m, k, n), std::move(out1))};
}

}  // namespace sharea::ops::backends
