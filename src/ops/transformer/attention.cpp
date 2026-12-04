// ops/transformer/attention.cpp —— SecureAttention 用户 API 壳实现
// （M3 定位收尾：BERT 完整化的 attention 段；组合路线/入域预缩放推导见
// attention.h 头注）
#include "ops/transformer/attention.h"

#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "registry/backend.h"
#include "share/arithmetic.h"
#include "share/truncation.h"

namespace sharea::ops {

namespace {

// ---- bind 载荷布局契约（conv.cpp 的 Im2ColParams 同模式：壳不 include
//      MatMulShape（§5.1-5 横向禁令），三个 uint32 字段与 matmul 后端
//      bind 侧 down cast 的 {M, K, N} 二进制一致——完整布局一致由端到端
//      对拍保证）----
struct MmbParams {
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t N;
};
static_assert(sizeof(MmbParams) == 3 * sizeof(std::uint32_t),
              "MmbParams must match matmul bind payload layout (M,K,N)");

// 壳侧 bind 辅助：构造 (op, backend) 的 kernel 并 bind {M, K, N}。
// 后端不存在/绑定失败：返回 nullptr（构造期延迟报错语义，matmul 壳同款）。
std::unique_ptr<IBackendKernel> make_bound_matmul(const char* backend, std::uint32_t M,
                                                  std::uint32_t K, std::uint32_t N) {
  const BackendMeta* meta = sharea::lookup("matmul", backend);
  if (meta == nullptr) {
    return nullptr;
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return nullptr;
  }
  std::unique_ptr<IBackendKernel> kernel(mk.value());
  MmbParams p{M, K, N};
  if (kernel->bind(&p).is_err()) {
    return nullptr;
  }
  return kernel;
}

// matmul 子步：y = x·W（raw scale 2s 环积**不截断**——matmul_ot 头定点语义
// 注记：重缩放归调用链，本壳逐段 trunc）。W 的 InputArg 原样透传
// （kLocalPlain/kShare 形态语义归 matmul 后端——server 明文 / 双方份额 /
// client 零份额占位三形态统一）。
Result<AdditiveShareZ64Plain> matmul_raw(IBackendKernel& mm, PartyCtx& ctx,
                                          AdditiveShareZ64Plain&& x,
                                          InputArg&& w_arg) {
  std::vector<InputArg> args;
  args.reserve(2);
  args.push_back(InputArg::from_share(Share(std::move(x))));
  args.push_back(std::move(w_arg));
  auto y = mm.online(ctx, args.data(), args.size());
  if (y.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(y.error());
  }
  auto ys = y.value()[0].as_z64_plain();
  if (ys.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(ys.error());
  }
  return Result<AdditiveShareZ64Plain>::ok(std::move(ys.value()));
}

// 份额拷贝（SecretVec 拷贝后 move 构造——bert_base clone_share 同模式；
// 原份额留给后续链步）。
AdditiveShareZ64Plain clone_share(const AdditiveShareZ64Plain& s) {
  SecretVec copy(s.payload());
  return AdditiveShareZ64Plain(std::move(copy));
}

// trunc 子步便捷封装（错误透传；share::trunc_share 在线 1 轮）。
Result<AdditiveShareZ64Plain> trunc_by(AdditiveShareZ64Plain&& in, unsigned bits,
                                        PartyCtx& ctx) {
  auto t = sharea::share::trunc_share(in, bits, ctx.party(), ctx.pool());
  if (t.is_err()) {
    return Result<AdditiveShareZ64Plain>::err(t.error());
  }
  return Result<AdditiveShareZ64Plain>::ok(std::move(t.value()));
}

}  // namespace

SecureAttention::SecureAttention(AttentionParams params, const char* backend_name) noexcept
    : m_params(params) {
  if (params.n_tokens == 0 || params.d_model == 0) {
    return;
  }
  if (params.prescale_bits > 12) {
    // 档位域（对齐 ln_fused 的 prescale_bits ∈ [0,12] 拒绝口径）。
    return;
  }
  // 4 个子 kernel 构造 + bind（组合路线：经注册表 lookup，不 include 算子头
  // ——attention.h 头注组合路线决策）。
  m_mm_proj = make_bound_matmul(backend_name, params.n_tokens, params.d_model,
                                params.d_model);
  if (m_mm_proj == nullptr) {
    return;
  }
  m_mm_qk = make_bound_matmul(backend_name, params.n_tokens, params.d_model,
                              params.n_tokens);
  if (m_mm_qk == nullptr) {
    return;
  }
  // softmax 的 bind 载荷 = 裸 uint32 指针（元素数 n；softmax 壳/后端约定
  // ——softmax.cpp 同注记）。n = n_tokens（S 的行宽 = M：Q·K^T 是 M×M）。
  {
    const BackendMeta* meta = sharea::lookup("softmax", backend_name);
    if (meta == nullptr) {
      return;
    }
    auto mk = sharea::make_kernel(*meta);
    if (mk.is_err()) {
      return;
    }
    m_sm.reset(mk.value());
    std::uint32_t n = params.n_tokens;
    if (m_sm->bind(&n).is_err()) {
      return;
    }
  }
  m_mm_y = make_bound_matmul(backend_name, params.n_tokens, params.n_tokens,
                             params.d_model);
  if (m_mm_y == nullptr) {
    return;
  }
  m_valid = true;
}

Status SecureAttention::offline(PartyCtx& ctx) {
  if (!m_valid) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "SecureAttention: invalid params"});
  }
  // offline 顺序 = online 消费顺序（FIFO 对账）：Q/K/V 投影 ×3 → QK^T →
  // softmax 逐 token ×M → ·V。子 kernel 的 offline 是池预检（幂等重复调用
  // 无害——stock 只读；错误立即透传（首个 shortage 即报））。
  for (int i = 0; i < 3; ++i) {
    SCL_UNWRAP(m_mm_proj->offline(ctx, ctx.pool()));
  }
  SCL_UNWRAP(m_mm_qk->offline(ctx, ctx.pool()));
  for (std::uint32_t tok = 0; tok < m_params.n_tokens; ++tok) {
    SCL_UNWRAP(m_sm->offline(ctx, ctx.pool()));
  }
  SCL_UNWRAP(m_mm_y->offline(ctx, ctx.pool()));
  return Status::ok();
}

Result<std::vector<Share>> SecureAttention::online(PartyCtx& ctx,
                                                    std::vector<InputArg> args) {
  if (!m_valid) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureAttention: invalid params"});
  }
  if (args.size() != 4) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument,
         "SecureAttention: expects 4 inputs (x, Wq, Wk, Wv)"});
  }
  const std::size_t md = static_cast<std::size_t>(m_params.d_model);
  const std::size_t m_count = static_cast<std::size_t>(m_params.n_tokens);
  // x：必须 kShare（M·D 元素）。
  if (args[0].kind != InputKind::kShare || args[0].share.size() != m_count * md) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch,
         "SecureAttention: x must be kShare of M*D elements"});
  }
  // Wq/Wk/Wv：kShare（D·D）或 kLocalPlain（D·D——角色校验在 matmul 后端）。
  for (std::size_t k = 1; k < 4; ++k) {
    const bool ok_len =
        (args[k].kind == InputKind::kShare)
            ? (args[k].share.size() == md * md)
            : (args[k].kind == InputKind::kLocalPlain && args[k].plain_len == md * md);
    if (!ok_len) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kShapeMismatch,
           "SecureAttention: Wq/Wk/Wv must be kShare or kLocalPlain of D*D elements"});
    }
  }
  // W 形态展开：kLocalPlain（server 明文——client 侧由 matmul 后端显式拒绝）
  // 或 kShare（双方份额 / client 零份额占位——matmul_ot 的 W 形态先例，
  // **原样透传**给子 matmul kernel，形态语义归 matmul 后端）。Wq/Wk/Wv 均
  // kShare 时 p 档位估计归调用方明文域分析（头注语义声明）。
  // w_args[q/k/v] = 该 W 的额外 InputArg（kLocalPlain/kShare 二选一；
  // 构造于公开 kind 分支——SCL_CT_PUB）。
  std::vector<InputArg> w_args[3];
  for (std::size_t k = 1; k < 4; ++k) {
    if (args[k].kind == InputKind::kLocalPlain) {
      w_args[k - 1].push_back(
          InputArg::from_plain(InputKind::kLocalPlain, args[k].plain, args[k].plain_len));
    } else {
      // kShare：Share move-only——拷贝载荷重构（InputArg 不可拷贝；
      // as_z64_plain() const& 的 SecretVec 拷贝路径）。
      auto ws = args[k].share.as_z64_plain();
      if (ws.is_err()) {
        return Result<std::vector<Share>>::err(ws.error());
      }
      w_args[k - 1].push_back(
          InputArg::from_share(Share(std::move(ws.value()))));
    }
  }

  // x 份额解包（三次投影各需独立载荷拷贝——as_z64_plain() const& 拷贝语义）。
  auto x_first = args[0].share.as_z64_plain();
  if (x_first.is_err()) {
    return Result<std::vector<Share>>::err(x_first.error());
  }

  // ---- 1) Q/K/V 投影（3 次 matmul raw 28 → trunc 14）----
  AdditiveShareZ64Plain q_rows, k_rows, v_rows;
  {
    // Q：x（拷贝载荷）·Wq。
    auto q_raw = matmul_raw(*m_mm_proj, ctx, clone_share(x_first.value()),
                            std::move(w_args[0][0]));
    if (q_raw.is_err()) {
      return Result<std::vector<Share>>::err(q_raw.error());
    }
    auto q_s = trunc_by(std::move(q_raw.value()), ctx.scale(), ctx);
    if (q_s.is_err()) {
      return Result<std::vector<Share>>::err(q_s.error());
    }
    q_rows = std::move(q_s.value());
    // K。
    auto k_raw = matmul_raw(*m_mm_proj, ctx, clone_share(x_first.value()),
                            std::move(w_args[1][0]));
    if (k_raw.is_err()) {
      return Result<std::vector<Share>>::err(k_raw.error());
    }
    auto k_s = trunc_by(std::move(k_raw.value()), ctx.scale(), ctx);
    if (k_s.is_err()) {
      return Result<std::vector<Share>>::err(k_s.error());
    }
    k_rows = std::move(k_s.value());
    // V。
    auto v_raw = matmul_raw(*m_mm_proj, ctx, std::move(x_first.value()),
                            std::move(w_args[2][0]));
    if (v_raw.is_err()) {
      return Result<std::vector<Share>>::err(v_raw.error());
    }
    auto v_s = trunc_by(std::move(v_raw.value()), ctx.scale(), ctx);
    if (v_s.is_err()) {
      return Result<std::vector<Share>>::err(v_s.error());
    }
    v_rows = std::move(v_s.value());
  }

  // ---- 2) T_raw = Q·K^T（matmul {M, D, M}——K^T 由 matmul 的 W 位布局
  //      K^T[D, M] 承载：调用方（本壳）传 K 行主序 [D, M] 形态即 K^T。
  //      **K 的转置是公开线性重排**（行主序 K[M·D] → K^T[D·M]）：份额域
  //      本地重排零通信（im2col 同语义——两方各对自己份额重排，份额之和的
  //      重排 = 重排之和）----
  SecretVec kt(static_cast<std::size_t>(m_params.d_model) * m_params.n_tokens);
  {
    const std::uint64_t* k_data = k_rows.data();
    for (std::uint32_t i = 0; i < m_params.d_model; ++i) {        // K^T 行 = K 的列
      for (std::uint32_t j = 0; j < m_params.n_tokens; ++j) {   // K^T 列 = K 的行
        // SCL 注：纯公开索引重排，无环运算。
        kt[static_cast<std::size_t>(i) * m_params.n_tokens + j] =
            k_data[static_cast<std::size_t>(j) * m_params.d_model + i];
      }
    }
  }
  AdditiveShareZ64Plain kt_share(std::move(kt));
  AdditiveShareZ64Plain t_rows;
  {
    std::vector<InputArg> qk_args;
    qk_args.reserve(2);
    qk_args.push_back(InputArg::from_share(Share(std::move(q_rows))));
    qk_args.push_back(InputArg::from_share(Share(std::move(kt_share))));
    auto t = m_mm_qk->online(ctx, qk_args.data(), qk_args.size());
    if (t.is_err()) {
      return Result<std::vector<Share>>::err(t.error());
    }
    auto ts = t.value()[0].as_z64_plain();
    if (ts.is_err()) {
      return Result<std::vector<Share>>::err(ts.error());
    }
    t_rows = std::move(ts.value());
  }

  // ---- 3) S = trunc(T_raw·c, 28 + p)（softmax 入域预缩放——头注推导）。
  //      精确定点记账：T_raw scale 28、c scale 14 → 积 scale 42；截
  //      42 − 14 = 28 位得 scale 14——p ≠ 0 的预缩放吸收在 c 的量化中
  //      （c_p = round(2^14/(√d·2^p))，运行时按公开参数 D/p 计算公开常数，
  //      无 CT 约束）：S 值 = T/(√d·2^p)·2^14 ✓ 头注推导的落地。trunc
  //      位数恒 28（与 p 无关——p 已入 c）。----
  AdditiveShareZ64Plain s_rows;
  {
    // c_p = round(2^14/(√D·2^p))（定点 14 位量化的 1/(√d·2^p)；公开常数——
    // p 的预缩放吸收在 c 的量化中，trunc 位数恒 28）。
    const double inv = 1.0 / (std::sqrt(static_cast<double>(m_params.d_model)) *
                              std::ldexp(1.0, static_cast<int>(m_params.prescale_bits)));
    const std::uint64_t c = static_cast<std::uint64_t>(
        std::llround(inv * 16384.0));
    const std::uint64_t two14 = std::uint64_t(1) << 14;
    if (c > two14) {
      // 域自查（D ≥ 1、p ≥ 0 时 1/(√D·2^p) ≤ 1——c ≤ 2^14 恒成立；防御式，
      // 公开值分支）。
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInternal, "SecureAttention: scale constant out of range"});
    }
    AdditiveShareZ64Plain scaled = t_rows.scale(c);
    auto s = trunc_by(std::move(scaled), 28, ctx);
    if (s.is_err()) {
      return Result<std::vector<Share>>::err(s.error());
    }
    s_rows = std::move(s.value());
  }

  // ---- 4) softmax 逐 token（M 次 online；softmax-ot 输出 scale 14）----
  AdditiveShareZ64Plain z_rows;
  {
    SecretVec z_all(m_count * m_count);
    for (std::uint32_t tok = 0; tok < m_params.n_tokens; ++tok) {
      SecretVec row(m_count);
      for (std::uint32_t j = 0; j < m_params.n_tokens; ++j) {
        row[j] = s_rows[static_cast<std::size_t>(tok) * m_params.n_tokens + j];
      }
      std::vector<InputArg> sm_args;
      sm_args.push_back(
          InputArg::from_share(Share(AdditiveShareZ64Plain(std::move(row)))));
      auto z = m_sm->online(ctx, sm_args.data(), sm_args.size());
      if (z.is_err()) {
        return Result<std::vector<Share>>::err(z.error());
      }
      auto zs = z.value()[0].as_z64_plain();
      if (zs.is_err()) {
        return Result<std::vector<Share>>::err(zs.error());
      }
      for (std::uint32_t j = 0; j < m_params.n_tokens; ++j) {
        z_all[static_cast<std::size_t>(tok) * m_params.n_tokens + j] = zs.value()[j];
      }
    }
    z_rows = AdditiveShareZ64Plain(std::move(z_all));
  }

  // ---- 5) Y_raw = Z·V（matmul {M, M, D}：x 位 = Z 份额、W 位 = V 份额
  //      ——双份额形态，同步骤 2 直组 InputArg）→ y = trunc(Y_raw, 14) ----
  AdditiveShareZ64Plain y_out;
  {
    std::vector<InputArg> y_args;
    y_args.reserve(2);
    y_args.push_back(InputArg::from_share(Share(std::move(z_rows))));
    y_args.push_back(InputArg::from_share(Share(std::move(v_rows))));
    auto y = m_mm_y->online(ctx, y_args.data(), y_args.size());
    if (y.is_err()) {
      return Result<std::vector<Share>>::err(y.error());
    }
    auto ys = y.value()[0].as_z64_plain();
    if (ys.is_err()) {
      return Result<std::vector<Share>>::err(ys.error());
    }
    auto y_s = trunc_by(std::move(ys.value()), ctx.scale(), ctx);
    if (y_s.is_err()) {
      return Result<std::vector<Share>>::err(y_s.error());
    }
    y_out = std::move(y_s.value());
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(std::move(y_out)));
  return Result<std::vector<Share>>::ok(std::move(out));
}

}  // namespace sharea::ops
