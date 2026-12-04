// ops/pool/maxpool.cpp —— SecureMaxPool 一等 kernel 壳实现
// （组合路线/归约协议见 maxpool.h 头注；协议精确性推导：
//   max(a,b) = b + ReLU(a−b) 的份额代数恒等式 + relu_fss 的 DCF/Beaver 精确性
//   ——无截断无近似，明文对拍 exact-match）
#include "ops/pool/maxpool.h"

#include <cstring>
#include <utility>
#include <vector>

#include "registry/backend.h"
#include "share/arithmetic.h"

namespace sharea::ops {

namespace {

// relu bind 载荷 = 裸 uint32 指针（元素数 n；relu 壳/后端约定——softmax 壳
// softmax.cpp 同注记。壳侧不 include ops/relu/relu.h（§5.1-5 横向禁令），
// 布局契约 = 单 uint32，由端到端对拍保证（conv 的 MmbParams 同模式的最简
// 退化形态））。
std::unique_ptr<IBackendKernel> make_bound_relu(const char* backend, std::uint32_t n) {
  const BackendMeta* meta = sharea::lookup("relu", backend);
  if (meta == nullptr) {
    return nullptr;
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return nullptr;
  }
  std::unique_ptr<IBackendKernel> kernel(mk.value());
  if (kernel->bind(&n).is_err()) {
    return nullptr;
  }
  return kernel;
}

// 窗口提取：x[C·H·W] -> buf[W·k]（W = C·out_h·out_w 窗口，k = k_h·k_w 元素；
// buf[w·k + idx] = x[c·H·W + (oh·k_h+kh)·in_w + (ow·k_w+kw)]，idx = kh·k_w+kw
// ——公开索引重排，本方份额域本地（零通信，im2col 同语义：两方各对自己的
// 份额执行，份额之和的重排 = 重排之和）。索引域：各项 < 2^32，size_t 提升
// 后无工程溢出（§4.4）。
void gather_windows(const std::uint64_t* x, const MaxPoolParams& p,
                     std::uint32_t out_h, std::uint32_t out_w,
                     std::uint32_t k_eff_h, std::uint32_t k_eff_w,
                     std::uint64_t* buf) {
  const std::size_t k = static_cast<std::size_t>(k_eff_h) * k_eff_w;
  for (std::uint32_t c = 0; c < p.channels; ++c) {
    for (std::uint32_t oh = 0; oh < out_h; ++oh) {
      for (std::uint32_t ow = 0; ow < out_w; ++ow) {
        const std::size_t w =
            (static_cast<std::size_t>(c) * out_h + oh) * out_w + ow;
        for (std::uint32_t kh = 0; kh < k_eff_h; ++kh) {
          for (std::uint32_t kw = 0; kw < k_eff_w; ++kw) {
            const std::size_t ih = static_cast<std::size_t>(oh) * k_eff_h + kh;
            const std::size_t iw = static_cast<std::size_t>(ow) * k_eff_w + kw;
            buf[w * k + static_cast<std::size_t>(kh) * k_eff_w + kw] =
                x[(static_cast<std::size_t>(c) * p.in_h + ih) * p.in_w + iw];
          }
        }
      }
    }
  }
}

}  // namespace

SecureMaxPool::SecureMaxPool(MaxPoolParams params, const char* backend_name) noexcept
    : m_params(params) {
  if (params.channels == 0 || params.in_h == 0 || params.in_w == 0 ||
      params.k_h == 0 || params.k_w == 0) {
    return;
  }
  // 标准不重叠池化：窗口恰分（同 AvgPool 的整除校验口径）。
  if (params.in_h % params.k_h != 0 || params.in_w % params.k_w != 0) {
    return;
  }
  m_out_h = params.in_h / params.k_h;
  m_out_w = params.in_w / params.k_w;
  m_k = params.k_h * params.k_w;
  if (m_k == 1) {
    // k=1 退化：恒等重排（零轮零物料）。
    m_valid = true;
    return;
  }
  // 逐轮子 kernel 构造 + bind（n = W·pairs_r；轮次结构 bind 时已定——
  // W/k 全是公开参数，无 CT 约束）。
  const std::size_t w_count =
      static_cast<std::size_t>(params.channels) * m_out_h * m_out_w;
  std::uint32_t cur = m_k;
  while (cur > 1) {
    const std::uint32_t pairs = cur / 2;
    const std::size_t n = w_count * pairs;
    if (n == 0 || n > 0xFFFFFFFFULL) {
      return;  // 工程域防御（uint32 bind 载荷上限）
    }
    m_rounds.push_back(make_bound_relu(backend_name, static_cast<std::uint32_t>(n)));
    if (m_rounds.back() == nullptr) {
      m_rounds.clear();
      return;
    }
    cur = pairs + (cur % 2);  // 奇元素轮空并入下一轮
  }
  m_valid = true;
}

Status SecureMaxPool::offline(PartyCtx& ctx) {
  if (!m_valid) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "SecureMaxPool: invalid params"});
  }
  // offline 顺序 = online 消费顺序（FIFO 对账）：逐轮 relu 池预检
  // （延迟语义同 matmul-ot：不足不报错，online 首报 shortage）。
  for (auto& sub : m_rounds) {
    SCL_UNWRAP(sub->offline(ctx, ctx.pool()));
  }
  return Status::ok();
}

Result<std::vector<Share>> SecureMaxPool::online(PartyCtx& ctx,
                                                  std::vector<InputArg> args) {
  if (!m_valid) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureMaxPool: invalid params"});
  }
  if (args.size() != 1 || args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureMaxPool: expects 1 kShare input (x)"});
  }
  const std::size_t chw =
      static_cast<std::size_t>(m_params.channels) * m_params.in_h * m_params.in_w;
  if (args[0].share.size() != chw) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureMaxPool: x shape mismatch"});
  }
  const std::size_t w_count =
      static_cast<std::size_t>(m_params.channels) * m_out_h * m_out_w;

  // ---- 1) 窗口提取（公开索引重排，本地零通信）----
  sharea::SecretVec cur(w_count * m_k);
  gather_windows(args[0].share.data(), m_params, m_out_h, m_out_w, m_params.k_h,
                 m_params.k_w, cur.data());
  std::uint32_t cur_per = m_k;  // 每窗口当前元素数

  // ---- 2) 归约锦标赛（逐轮：配对差 → 批量 relu → 本地加 b；轮空直传）----
  // 批量语义：第 r 轮全部 W 窗口的全部 pairs 配对一次 relu online 调用
  // （窗口间独立——协议批量化，非逐对串行）。
  for (std::size_t round = 0; round < m_rounds.size(); ++round) {
    const std::uint32_t pairs = cur_per / 2;
    const std::uint32_t odd = cur_per % 2;
    const std::size_t n = w_count * pairs;

    // diff = a − b（全部配对，本地环减；SecretVec 域——秘密份额，§4.2）。
    sharea::SecretVec diff(n);
    for (std::size_t w = 0; w < w_count; ++w) {
      for (std::uint32_t p = 0; p < pairs; ++p) {
        const std::size_t a = w * cur_per + 2 * p;
        const std::size_t b = a + 1;
        // SCL_WRAPAROUND: 环减法（配对差），有意环绕（development-plan §2.1）。
        diff[w * pairs + p] = cur[a] - cur[b];
      }
    }

    // 批量 relu：m = b + ReLU(a−b)（relu_fss 精确 DReLU·x——同 scale 输出）。
    sharea::SecretVec next(w_count * (pairs + odd));
    if (n > 0) {
      std::vector<InputArg> relu_args;
      relu_args.push_back(
          InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(diff)))));
      auto r = m_rounds[round]->online(ctx, relu_args.data(), relu_args.size());
      if (r.is_err()) {
        return Result<std::vector<Share>>::err(r.error());
      }
      auto rs = r.value()[0].as_z64_plain();
      if (rs.is_err()) {
        return Result<std::vector<Share>>::err(rs.error());
      }
      const sharea::AdditiveShareZ64Plain& relu_share = rs.value();
      for (std::size_t w = 0; w < w_count; ++w) {
        for (std::uint32_t p = 0; p < pairs; ++p) {
          const std::size_t b_idx = w * cur_per + 2 * p + 1;
          // SCL_WRAPAROUND: 环加法（m = b + ReLU(a−b)），有意环绕。
          next[w * (pairs + odd) + p] = cur[b_idx] + relu_share[w * pairs + p];
        }
      }
    }
    // 轮空元素直传（每窗口末元素，cur_per 奇时）。
    if (odd != 0) {
      for (std::size_t w = 0; w < w_count; ++w) {
        // SCL 注：纯公开索引搬运，无环运算。
        next[w * (pairs + odd) + pairs] = cur[w * cur_per + cur_per - 1];
      }
    }
    cur = std::move(next);
    cur_per = pairs + odd;
  }

  // ---- 3) 输出（cur[w] = 窗口 w 的 max；与输入同 scale——协议精确）----
  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(cur))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

}  // namespace sharea::ops
