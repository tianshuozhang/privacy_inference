// ops/pool/pool.cpp —— SecureAvgPool 壳实现（development-plan.md §6.3-4）
//
// ============ 非 2 幂窗口的精度语义推导（pool.h 头注承诺的结论）============
// k = k_h·k_w（非 2 幂），inv_k = round(2^s / k)（公开常数，定点 s 编码的
// 1/k 近似）。协议计算 y = floor(sum·inv_k / 2^s)；精确均值 avg = sum/k。
// 设 inv_k = 2^s/k + ε（|ε| ≤ 0.5）：
//   y = floor(sum/k + sum·ε/2^s)  ->  |y − avg| < 1 + |sum|/(2·2^s)
// （floor 误差 1 + inv_k 舍入项放大）。这是标准定点除法口径（CrypTen/
// Cheetah 同路线），exact-match 只对"同一 inv_k 语义"的 oracle 成立：
// 测试 oracle = arith_shift(sum·inv_k, s)（与协议同式）——语义对拍
// exact-match；与真实 avg 的偏差单独断言上界（见 tests/ops_conv_test.cc）。
#include "ops/pool/pool.h"

#include <bit>
#include <utility>

#include "share/arithmetic.h"
#include "share/truncation.h"

namespace sharea::ops {

namespace {

// 窗口内份额域本地相加：x[C, H, W] -> sum[C, out_h, out_w]（零通信——
// 纯公开索引重排的加法聚合，两方各对自己的份额执行，份额之和的聚合 =
// 聚合之和）。索引域：各项 < 2^32，size_t 提升后无工程溢出（§4.4）。
void pool_sum(const std::uint64_t* x, const PoolParams& p, std::uint32_t out_h,
              std::uint32_t out_w, std::uint64_t* sum) {
  for (std::uint32_t c = 0; c < p.channels; ++c) {
    const std::uint64_t* xc = x + static_cast<std::size_t>(c) * p.in_h * p.in_w;
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
      for (std::uint32_t ow = 0; ow < out_w; ++ow) {
        std::uint64_t acc = 0;
        for (std::uint32_t kh = 0; kh < p.k_h; ++kh) {
          for (std::uint32_t kw = 0; kw < p.k_w; ++kw) {
            // SCL_WRAPAROUND: 环加法（窗口聚合），有意环绕（§2.1）。
            const std::size_t ih = static_cast<std::size_t>(oh) * p.k_h + kh;
            const std::size_t iw = static_cast<std::size_t>(ow) * p.k_w + kw;
            acc += xc[ih * p.in_w + iw];
          }
        }
        sum[(static_cast<std::size_t>(c) * out_h + oh) * out_w + ow] = acc;
      }
    }
  }
}

}  // namespace

SecureAvgPool::SecureAvgPool(PoolParams params) noexcept : m_params(params) {
  if (params.channels == 0 || params.in_h == 0 || params.in_w == 0 ||
      params.k_h == 0 || params.k_w == 0) {
    return;
  }
  // 标准不重叠池化：窗口恰分（整除校验——余数窗口丢弃是 valid 语义的池化
  // 变体，M2 不引入；非整除拒绝，调用方保证）。
  if (params.in_h % params.k_h != 0 || params.in_w % params.k_w != 0) {
    return;
  }
  m_out_h = params.in_h / params.k_h;
  m_out_w = params.in_w / params.k_w;
  m_k = params.k_h * params.k_w;
  m_valid = true;
}

Status SecureAvgPool::offline(PartyCtx& ctx) {
  if (!m_valid) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "SecureAvgPool: invalid params"});
  }
  // k 为 2 的幂：右移路径零物料。k 非 2 幂：trunc 物料（s = ctx.scale()）——
  // 池预检语义同 matmul-ot offline（不足不在此报错，online 首报 shortage）。
  if (std::has_single_bit(m_k)) {
    return Status::ok();
  }
  (void)ctx.pool().stock(sharea::share::trunc_material_type(ctx.scale()),
                         [&] {
                           Shape sh;
                           sh.dims[0] = static_cast<std::uint32_t>(
                               static_cast<std::size_t>(m_params.channels) * m_out_h *
                               m_out_w);
                           sh.ndim = 1;
                           return sh;
                         }());
  return Status::ok();
}

Result<std::vector<Share>> SecureAvgPool::online(PartyCtx& ctx,
                                                  std::vector<InputArg> args) {
  if (!m_valid) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureAvgPool: invalid params"});
  }
  if (args.size() != 1 || args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureAvgPool: expects 1 kShare input (x)"});
  }
  const std::size_t chw = static_cast<std::size_t>(m_params.channels) *
                          m_params.in_h * m_params.in_w;
  if (args[0].share.size() != chw) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureAvgPool: x shape mismatch"});
  }

  // 1) 窗口加法（份额域本地，零通信）。中间/输出载荷均为份额（秘密）：
  //    SecretVec（§4.2）。
  const std::size_t out_n = static_cast<std::size_t>(m_params.channels) * m_out_h *
                            m_out_w;
  sharea::SecretVec sum(out_n);
  pool_sum(args[0].share.data(), m_params, m_out_h, m_out_w, sum.data());
  sharea::AdditiveShareZ64Plain sum_share(std::move(sum));

  // 2) 除以 k（两条路径均经 trunc 协议——份额不能单方右移：低位是两方
  //    份额之和，单方右移丢失进位；只有公开值才能直接右移）：
  //    2a) k 为 2 的幂：trunc log2(k) 位（= floor(sum/k)，零误差——2 幂
  //        截断的 floor 语义即精确除法；pool.h 头注路径 1）。
  //    2b) k 非 2 的幂：scale(inv_k)（公开常数数乘，本地）+ trunc s 位
  //        （inv_k = round(2^s/k)——floor(sum·inv_k/2^s) 语义，文件头
  //        精度推导；pool.h 头注路径 2）。
  // scaled：除法缩放后的份额（2a 路径 = sum_share 的 move 复用；2b 路径
  // = scale 产出的新份额——两路径统一对象名，移动语义无拷贝）。
  sharea::AdditiveShareZ64Plain scaled(std::move(sum_share));
  unsigned trunc_bits = 0;
  if (std::has_single_bit(m_k)) {
    trunc_bits = static_cast<unsigned>(std::countr_zero(m_k));  // log2(k)
  } else {
    const unsigned s = ctx.scale();
    const std::uint64_t inv_k =
        (std::uint64_t(1) << s) / m_k + ((std::uint64_t(1) << s) % m_k + m_k / 2) / m_k;
    // inv_k = round(2^s / k)（公开常数数乘——AdditiveShare::scale 本地环乘）。
    scaled = scaled.scale(inv_k);
    trunc_bits = s;
  }
  // trunc 协议（truncation.h；在线 1 轮；trunc_bits=0（k=1 退化）跳过）。
  if (trunc_bits == 0) {
    std::vector<Share> out;
    out.reserve(1);
    out.push_back(sharea::Share(std::move(scaled)));
    return Result<std::vector<Share>>::ok(std::move(out));
  }
  auto trunced = sharea::share::trunc_share(scaled, trunc_bits, ctx.party(), ctx.pool());
  if (trunced.is_err()) {
    return Result<std::vector<Share>>::err(trunced.error());
  }
  std::vector<Share> out;
  out.reserve(1);
  out.push_back(sharea::Share(std::move(trunced).value()));
  return Result<std::vector<Share>>::ok(std::move(out));
}

}  // namespace sharea::ops
