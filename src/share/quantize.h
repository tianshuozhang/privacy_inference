// share/quantize.h —— 定点编码/量化工具（development-plan.md §2.1/§2.2、§6.1-5）
//
// 定点编码（主文档 §2.1）：x_real = x_int / 2^s，s 默认 14 可配，不用浮点。
//
// headroom 位策略（主文档 §2.2："Z64 + s=14 下必须保留 headroom 位——环顶
// 留位防溢出"）：
// - 编码域：|x_int| < 2^62（1 bit headroom，s=14 时实数域约 ±2^48——深度网络
//   激活远小于此；上限断言在 encode 入口强制）；
// - headroom 的存在使截断协议（truncation.h 正确性注记）在 |x_signed| < 2^62
//   域内精确；层间乘 2^s 重缩放（trunc 链）同样依赖该域；
// - required_headroom(layers, s)：层数 → 建议额外 headroom 位的简化估算
//   （每层"乘 2^s + 截断回 s"链的累积漂移界——精确误差累积建模 M2 基准时
//   细化，当前提供保守上界：无额外位需求（截断精确）+ 乘加增长的 1 bit 层
//   余量建议；任务边界注记：乘法协议误差 M2 kernel 时补入模型）。
//
// 依赖方向（§5.1）：share 层——不 include crypto/*（check-deps 规则 2）。
#ifndef SHAREA_SHARE_QUANTIZE_H_
#define SHAREA_SHARE_QUANTIZE_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "utils/result.h"

namespace sharea::share {

// 默认定点小数位（development-plan.md §2.1：s 默认 14 可配）。
inline constexpr unsigned kDefaultScale = 14;

// 定点编码 headroom 上限（|x_int| < 2^62，1 bit headroom——与 truncation.h
// 的精确域一致；上限断言入口强制）。
inline constexpr std::int64_t kMaxFixedPoint = (std::int64_t(1) << 62) - 1;
inline constexpr std::int64_t kMinFixedPoint = -kMaxFixedPoint;

// encode：实数向量 -> 定点整数向量（x_int = round(x_real * 2^s)）。
// - 舍入：最近偶数舍入（round-half-even，std::nearbyint 默认 FP 舍入模式；
//   确定性可复现，与 NumPy 默认 np.round 一致——明文对拍口径 §4.4-1）；
// - headroom 检查：|x_int| ≥ 2^62 返回 kInvalidArgument（错误信息只含
//   元素序号——公开元数据，§4.8）；
// - 返回 std::vector<int64_t>（明文数据——非秘密存储，SecretVec 仅强制于
//   份额/密钥类秘密，编码输入/输出是明文模型数据）；
// - span 用 std::span（M1-6.1-2 依赖决策：中性层不引 gsl，std::span 是
//   coding-standard §3 gsl::span 的同语义本地映射，M3 统一评估迁移）。
[[nodiscard]] Result<std::vector<std::int64_t>> encode(std::span<const double> real_vec,
                                                        unsigned s = kDefaultScale);

// decode：定点整数向量 -> 实数向量（x_real = x_int / 2^s）。
// 精度：|x_real − decode(encode(x_real))| ≤ 2^−(s+1)（半步长，最近舍入）。
[[nodiscard]] std::vector<double> decode(std::span<const std::int64_t> fixed_vec,
                                         unsigned s = kDefaultScale);

// required_headroom：层数 → 建议 headroom 位（简化估算，见头注；保守上界）。
// 返回建议额外保留位（0 = 无额外需求——截断在域内精确）。
unsigned required_headroom(unsigned layers, unsigned s = kDefaultScale);

}  // namespace sharea::share

#endif  // SHAREA_SHARE_QUANTIZE_H_
