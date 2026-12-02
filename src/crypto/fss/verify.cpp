// crypto/fss/verify.cpp —— DCF key cut-and-choose 实现（M4-6.5-5）。
// 协议/安全语义推导见 verify.h 头注。
#include "crypto/fss/verify.h"

#include <vector>

namespace sharea::crypto::fss {

namespace {

// 功能性抽查：对一对 key 做 n_test 个随机点的 eval 关系式验证
//（eval(0)−eval(x) ≟ (x<α)·Δ——与 fss_test 的 PBT 同口径，抽样版）。
bool check_pair_functional(const DcfKey& k0, const DcfKey& k1,
                            std::uint64_t alpha, std::uint64_t delta,
                            sharea::crypto::prg::Prg& prg, unsigned n_test) {
  std::vector<std::uint64_t> xs(n_test);
  prg.fill(xs.data(), n_test);
  for (unsigned t = 0; t < n_test; ++t) {
    const std::uint64_t x = xs[t];
    // 两方 eval（Eval 侧公开测试点——验证轮的 x 是公开抽查点）。
    const std::uint64_t e0 = dcf_eval(k0, x);
    const std::uint64_t e1 = dcf_eval(k1, x);
    // 关系式（fss_test 同口径）：e0 − e1 ≡ (x < α)·Δ（mod 2^64）。
    // SCL_WRAPAROUND: 环减法（两方差式），有意环绕。
    const std::uint64_t diff = e0 - e1;
    const std::uint64_t expect =
        (x < alpha) ? delta : 0ull;  // 公开 x/α/Δ——验证轮公开值
    if (diff != expect) {
      return false;
    }
  }
  return true;
}

}  // namespace

Status verify_dcf_keys(const DcfKey* const* keys0, const DcfKey* const* keys1,
                        const std::uint64_t* alphas, const std::uint64_t* deltas,
                        std::size_t len, unsigned k, unsigned n_test,
                        sharea::crypto::prg::Prg& prg) {
  if (keys0 == nullptr || keys1 == nullptr || alphas == nullptr ||
      deltas == nullptr || len == 0) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "verify_dcf_keys: null/empty inputs"});
  }
  if (k == 0 || k > len) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "verify_dcf_keys: k must be in [1, len]"});
  }
  // 抽查选点：prg 流选 k 个不重复索引（Fisher-Yates 风格简化——
  // k ≤ len 下抽 k 个）。
  std::vector<std::size_t> idx(len);
  for (std::size_t i = 0; i < len; ++i) {
    idx[i] = i;
  }
  std::vector<std::uint64_t> picks(len);
  prg.fill(picks.data(), len);
  // 简化抽取：按 picks 排序取前 k 的索引（确定性、无重复——排序法）。
  std::vector<std::pair<std::uint64_t, std::size_t>> ranked(len);
  for (std::size_t i = 0; i < len; ++i) {
    ranked[i] = {picks[i], i};
  }
  // 选择排序前 k（k 小，O(k·len) 可接受——验证轮非热路径）。
  for (std::size_t i = 0; i < k; ++i) {
    std::size_t min_j = i;
    for (std::size_t j = i + 1; j < len; ++j) {
      if (ranked[j].first < ranked[min_j].first) {
        min_j = j;
      }
    }
    std::swap(ranked[i], ranked[min_j]);
  }
  // 逐对功能抽查（检出任一失败即中止——abort-with-detection）。
  for (std::size_t i = 0; i < k; ++i) {
    const std::size_t which = ranked[i].second;
    if (!check_pair_functional(*keys0[which], *keys1[which], alphas[which],
                               deltas[which], prg, n_test)) {
      // 消息不含秘密（§4.8）——仅索引（公开元数据）与轮次。
      return Status::err({SclErrorCode::kVerificationFailed,
                          "verify_dcf_keys: verification failed (round)"});
    }
  }
  return Status::ok();
}

}  // namespace sharea::crypto::fss
