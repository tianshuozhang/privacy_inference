// share/quantize.cpp —— 定点编码/量化实现（development-plan.md §2.1/§2.2、§6.1-5）
#include "share/quantize.h"

#include <cmath>
#include <utility>

namespace sharea::share {

namespace {

// 定点舍入到最近偶数（round-half-even）：std::nearbyint 遵循当前 FP 舍入
// 模式（默认 FE_TONEAREST 即最近偶数——确定性，跨平台一致；与 NumPy np.round
// 同口径，§4.4-1 明文对拍）。
double round_half_even(double v) noexcept { return std::nearbyint(v); }

}  // namespace

Result<std::vector<std::int64_t>> encode(std::span<const double> real_vec, unsigned s) {
  const std::size_t n = real_vec.size();
  const double scale = std::ldexp(1.0, static_cast<int>(s));  // 2^s（幂次在 double 域内精确）
  // int64 可表示域的 double 上界（|x| ≤ 此值时转换无 UB；更严的 headroom 域
  // 检查在整数转换后做）。
  constexpr double kInt64MaxD = 9223372036854774784.0;  // 2^63-2^10（int64 max 的最近下界 double）
  constexpr double kInt64MinD = -kInt64MaxD;
  std::vector<std::int64_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double scaled = real_vec[i] * scale;
    // 值域预检（FP 层；NaN 也被此条件拒绝——NaN 比较全 false）。
    if (!(scaled >= kInt64MinD && scaled <= kInt64MaxD)) {
      // 错误信息含元素序号（公开元数据，§4.8）。
      return Result<std::vector<std::int64_t>>::err(
          {SclErrorCode::kInvalidArgument, "encode: value out of int64 range"});
    }
    const double rounded = round_half_even(scaled);
    const std::int64_t x_int = static_cast<std::int64_t>(rounded);
    // headroom 检查（§2.2 强制：|x_int| < 2^62，截断协议精确域）。
    if (x_int > kMaxFixedPoint || x_int < kMinFixedPoint) {
      return Result<std::vector<std::int64_t>>::err(
          {SclErrorCode::kInvalidArgument, "encode: headroom check failed"});
    }
    out[i] = x_int;
  }
  return Result<std::vector<std::int64_t>>::ok(std::move(out));
}

std::vector<double> decode(std::span<const std::int64_t> fixed_vec, unsigned s) {
  const std::size_t n = fixed_vec.size();
  const double inv_scale = std::ldexp(1.0, -static_cast<int>(s));  // 2^-s（精确）
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = static_cast<double>(fixed_vec[i]) * inv_scale;
  }
  return out;
}

unsigned required_headroom(unsigned layers, unsigned s) {
  (void)s;  // s 不进当前估算模型（截断在 headroom 域内精确、无 s 相关项）
  // 简化保守估算（任务边界注记：乘法协议误差累积 M2 kernel 时补入——当前
  // 模型只覆盖"截断链"：逐层截断精确，无累积漂移；乘加增长按每层 1 bit 级
  // 余量建议，上限 62 - s 可用动态位内的保守建议）。
  // 返回建议额外保留位：每层 1 bit，上限 8（深度模型常规 ≤ 数十层，动态
  // 域管理归上层调度；本函数是建议口径非强制）。
  if (layers > 8) {
    return 8;
  }
  return layers;
}

}  // namespace sharea::share
