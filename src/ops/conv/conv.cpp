// ops/conv/conv.cpp —— SecureConv 用户 API 壳实现（development-plan.md §2.2
// "Conv 统一 im2col → MatMul"、§6.3-4）
#include "ops/conv/conv.h"

#include <cstring>
#include <utility>

#include "registry/backend.h"

namespace sharea::ops {

namespace {

// ---- 布局契约静态保证（横向依赖决策的完整性注记）----
// Im2ColParams 与 matmul 后端 bind 侧 down cast 的目标布局（三个 uint32
// M/K/N 顺序字段）二进制一致。conv 不 include MatMulShape（§5.1-5），
// 此处以字段数/类型编译期自查（完整布局一致由测试对拍保证——conv 端到端
// exact-match 必然经过 matmul 后端的 bind/online 全路径）。
static_assert(sizeof(Im2ColParams) == 3 * sizeof(std::uint32_t),
              "Im2ColParams must match matmul bind payload layout (M,K,N)");

// im2col：本方份额本地重排（公开线性变换，零通信——秘密性保持：两方各对
// 自己的份额做同样重排，份额之和的重排 = 重排之和）。
//
// 输入：x_share[C·H·W]（行主序 [c][h][w]）；参数 p（公开）；
// 输出：col[C·k_h·k_w, out_h·out_w]（行主序 [c·k_h·k_w + kh·k_w + kw][oh·out_w + ow]
// ——与权重重排后的 [out_c, C·k_h·k_w] · [C·k_h·k_w, out_h·out_w] 对齐）。
//
// 索引计算（coding-standard §4.4：size_t + 域内断言——索引项均 < 2^32，
// 乘积经 size_t 提升后 < 2^42，无工程溢出）。
void im2col_share(const std::uint64_t* x, const ConvParams& p,
                  std::uint32_t out_h, std::uint32_t out_w, std::uint64_t* col) {
  const std::size_t kw = p.k_w;
  const std::size_t ohw = static_cast<std::size_t>(out_h) * out_w;
  for (std::uint32_t c = 0; c < p.in_c; ++c) {
    for (std::uint32_t kh = 0; kh < p.k_h; ++kh) {
      for (std::uint32_t kw_idx = 0; kw_idx < p.k_w; ++kw_idx) {
        const std::size_t row =
            (static_cast<std::size_t>(c) * p.k_h + kh) * kw + kw_idx;
        for (std::uint32_t oh = 0; oh < out_h; ++oh) {
          const std::size_t ih =
              static_cast<std::size_t>(oh) * p.stride_h + kh - p.pad_h;
          for (std::uint32_t ow = 0; ow < out_w; ++ow) {
            const std::size_t iw =
                static_cast<std::size_t>(ow) * p.stride_w + kw_idx - p.pad_w;
            std::uint64_t v = 0;
            // 边界判定分支仅依赖公开值（坐标/参数），SCL_CT_PUB 语义；
            // 填充区取 0（公开常量——0 份额两方一致，秘密性无影响）。
            if (ih < p.in_h && iw < p.in_w) {
              v = x[(static_cast<std::size_t>(c) * p.in_h + ih) * p.in_w + iw];
            }
            col[row * ohw + static_cast<std::size_t>(oh) * out_w + ow] = v;
          }
        }
      }
    }
  }
}

// 权重重排：W[out_c, C, k_h, k_w] -> Wr[out_c, C·k_h·k_w]（行主序展开——
// 同一布局的直接展平，纯拷贝重排；公开变换，对明文/份额同样适用）。
void reorder_weight(const std::uint64_t* w, const ConvParams& p, std::uint64_t* wr) {
  const std::size_t kk = static_cast<std::size_t>(p.in_c) * p.k_h * p.k_w;
  for (std::uint32_t oc = 0; oc < p.out_c; ++oc) {
    for (std::uint32_t c = 0; c < p.in_c; ++c) {
      for (std::uint32_t kh = 0; kh < p.k_h; ++kh) {
        for (std::uint32_t kw = 0; kw < p.k_w; ++kw) {
          const std::size_t src =
              ((static_cast<std::size_t>(oc) * p.in_c + c) * p.k_h + kh) * p.k_w + kw;
          const std::size_t dst =
              (static_cast<std::size_t>(c) * p.k_h + kh) * p.k_w + kw;
          wr[static_cast<std::size_t>(oc) * kk + dst] = w[src];
        }
      }
    }
  }
}

}  // namespace

SecureConv::SecureConv(ConvParams params, const char* backend_name) noexcept
    : m_params(params) {
  // ---- 1) 参数校验（公开值；错误延迟报——构造无 Result 通道，同 matmul 壳）----
  if (params.in_c == 0 || params.in_h == 0 || params.in_w == 0 ||
      params.out_c == 0 || params.k_h == 0 || params.k_w == 0 ||
      params.stride_h == 0 || params.stride_w == 0) {
    return;
  }
  // 核不越输入（含填充后域）：k ≤ H + 2·pad（核大于有效域 -> 输出为空，拒绝）。
  if (params.k_h > params.in_h + 2 * params.pad_h ||
      params.k_w > params.in_w + 2 * params.pad_w) {
    return;
  }
  const std::uint64_t oh64 =
      (static_cast<std::uint64_t>(params.in_h) + 2 * params.pad_h - params.k_h) /
          params.stride_h +
      1;
  const std::uint64_t ow64 =
      (static_cast<std::uint64_t>(params.in_w) + 2 * params.pad_w - params.k_w) /
          params.stride_w +
      1;
  if (oh64 == 0 || ow64 == 0 || oh64 > 0xFFFFFFFFULL || ow64 > 0xFFFFFFFFULL) {
    return;
  }
  m_out_h = static_cast<std::uint32_t>(oh64);
  m_out_w = static_cast<std::uint32_t>(ow64);
  m_params_valid = true;

  // ---- 2) 注册表动态 lookup matmul 后端（横向依赖决策：运行时 lookup，
  // 无编译期 include ops/matmul——§5.1-5 不触碰，§2.2 协议复用完整保留）----
  const BackendMeta* meta = sharea::lookup("matmul", backend_name);
  if (meta == nullptr) {
    return;
  }
  auto mk = sharea::make_kernel(*meta);
  if (mk.is_err()) {
    return;
  }
  IBackendKernel* kernel = mk.value();
  m_kernel.reset(kernel);

  // bind 载荷：Im2ColParams{M=out_c, K=C·k_h·k_w, N=out_h·out_w}（布局契约
  // 见 conv.h；bind 调用内完成拷贝——registry 生命周期契约）。
  Im2ColParams bind_params;
  bind_params.M = m_params.out_c;
  bind_params.K = m_params.in_c * m_params.k_h * m_params.k_w;
  bind_params.N = m_out_h * m_out_w;
  Status s = kernel->bind(&bind_params);
  if (s.is_err()) {
    m_kernel.reset();
    return;
  }
  m_meta = meta;
}

Status SecureConv::offline(PartyCtx& ctx) {
  if (m_kernel == nullptr) {
    return Status::err({SclErrorCode::kUnsupported, "SecureConv: backend not bound"});
  }
  return m_kernel->offline(ctx, ctx.pool());
}

Result<std::vector<Share>> SecureConv::online(PartyCtx& ctx, std::vector<InputArg> args) {
  if (m_kernel == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "SecureConv: backend not bound"});
  }
  if (args.size() != 2 && args.size() != 3) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument,
         "SecureConv: expects 2 inputs (x, W) or 3 (with bias)"});
  }
  // x：必须 kShare（与 matmul 后端契约一致——x 输入形态展开在后端，此处长度校验）。
  if (args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureConv: x must be kShare"});
  }
  const std::size_t x_len = args[0].share.size();
  const std::size_t chw = static_cast<std::size_t>(m_params.in_c) * m_params.in_h *
                          m_params.in_w;
  if (x_len != chw) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureConv: x shape mismatch"});
  }
  // W：kShare（长度校验）或 kLocalPlain（长度校验；角色校验在 matmul 后端）。
  const std::size_t w_len = static_cast<std::size_t>(m_params.out_c) * m_params.in_c *
                            m_params.k_h * m_params.k_w;
  const std::size_t w_given = args[1].kind == InputKind::kShare
                                  ? args[1].share.size()
                                  : args[1].plain_len;
  if (w_given != w_len) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureConv: W shape mismatch"});
  }
  // bias（可选）：公开值（kLocalPlain/kPublicConst），out_c 元素。
  if (args.size() == 3 &&
      (args[2].kind == InputKind::kShare || args[2].plain_len != m_params.out_c)) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kShapeMismatch, "SecureConv: bias must be plain of out_c"});
  }

  // ---- 1) im2col：本方 x 份额本地重排（公开线性变换，零通信）----
  // 中间缓冲是本方份额（秘密数据）：vector<uint64_t> 违规（§4.2）——
  // 直接构造 SecretVec 传递。
  const std::size_t kk = static_cast<std::size_t>(m_params.in_c) * m_params.k_h *
                         m_params.k_w;
  const std::size_t ohw = static_cast<std::size_t>(m_out_h) * m_out_w;
  sharea::SecretVec col(kk * ohw);
  im2col_share(args[0].share.data(), m_params, m_out_h, m_out_w, col.data());

  // ---- 2) W 重排（本地公开线性变换；两形态统一重排到 wr）----
  // kShare：份额重排（秘密数据——wr 用 SecretVec，§4.2）；
  // kLocalPlain：明文重排（server 侧；client 侧按 conv.h 契约传 kShare 的
  // 0 份额——0 重排仍为 0）。形态保持透传给 matmul 后端（LocalPlain 的
  // "server 明文/<W>_client=0"语义在后端）。
  sharea::SecretVec wr(w_len);
  const bool w_is_share = (args[1].kind == InputKind::kShare);
  if (w_is_share) {
    reorder_weight(args[1].share.data(), m_params, wr.data());
  } else {
    reorder_weight(args[1].plain, m_params, wr.data());
  }

  // ---- 3) Beaver matmul（经注册表绑定的 matmul 后端 kernel；1 轮）----
  // 操作数对接（matmul 后端契约 y[M,N] = x[M,K]·W[K,N]——W 在**右操作数位**，
  // matmul_ot.h/material_gen.cpp 的 b[t*n+j] 布局；本注释是 M2-6.3-4 修复的
  // 根因记录：此前把 col 放 x 位/Wr 放 W 位（两个操作数各错位）——对拍全挂）：
  //   x 位（M×K = out_c×kk）= Wr（权重重排，步骤 2）；
  //   W 位（K×N = kk×ohw）= col（im2col，步骤 1）。
  // 即 conv 语义 y = Wr·col = W·im2col(x)（标准 im2col 卷积公式）。
  // W 位形态（Beaver 对称）：份额形态直接 move（col 本方份额）；
  // kLocalPlain 的 W（权重）现在在 **x 位**——matmul 的 x 位仅收 kShare，故
  // conv 在此把 LocalPlain W 份额化：server <W>_s = W、client <W>_s = 0
  // （加法份额的合法拆分——明文绝不上信道的语义保持：client 只持 0）。
  std::vector<InputArg> mm_args;
  mm_args.reserve(2);
  if (w_is_share) {
    sharea::AdditiveShareZ64Plain w_share(std::move(wr));
    mm_args.push_back(InputArg::from_share(sharea::Share(std::move(w_share))));
  } else if (ctx.is_server()) {
    // server：明文 W 份额化（<W>_server = W）——本地代入，绝不上信道。
    sharea::AdditiveShareZ64Plain w_share(std::move(wr));
    mm_args.push_back(InputArg::from_share(sharea::Share(std::move(w_share))));
  } else {
    // client 持 W 明文 = 调用方编排错误（server 持权重的 2PC 主轴，§2.1；
    // matmul_ot 同语义显式拒绝——conv 壳透传同一纪律）。
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "SecureConv: LocalPlain W on client"});
  }
  {
    sharea::AdditiveShareZ64Plain col_share(std::move(col));
    mm_args.push_back(InputArg::from_share(sharea::Share(std::move(col_share))));
  }

  auto y = m_kernel->online(ctx, mm_args.data(), mm_args.size());
  if (y.is_err()) {
    return y;
  }

  // ---- 4) bias 并入（可选；公开常量份额化：P0 并入、P1 不动——零交互）----
  // bias 是公开值：P0 直接加进本方输出份额（两份之和含 bias，加法份额化）。
  if (args.size() == 3 && ctx.party_id() == 0) {
    const std::uint64_t* bias = args[2].plain;
    auto y_share = y.value()[0].as_z64_plain();
    if (y_share.is_err()) {
      return Result<std::vector<Share>>::err(y_share.error());
    }
    // 逐输出元素 += bias[oc]（y 行主序 [oc][oh][ow]——每个 oc 段加同一 bias）。
    // take_payload + rebind 就地修改（AdditiveShare 无逐元素公开值入口——
    // 与 examples/mnist_lenet fc_one_layer 同模式）。
    sharea::SecretVec payload = y_share.value().take_payload();
    std::uint64_t* p = payload.data();
    for (std::uint32_t oc = 0; oc < m_params.out_c; ++oc) {
      const std::uint64_t b = bias[oc];
      std::uint64_t* seg = p + static_cast<std::size_t>(oc) * ohw;
      for (std::size_t i = 0; i < ohw; ++i) {
        // SCL_WRAPAROUND: 环加法（公开 bias 并入份额），有意环绕。
        seg[i] += b;
      }
    }
    y_share.value().rebind(std::move(payload));
    // 替换输出（y 的 vector<Share> 持有旧份额——重建单元素 vector）。
    std::vector<Share> out;
    out.reserve(1);
    out.push_back(sharea::Share(std::move(y_share).value()));
    return Result<std::vector<Share>>::ok(std::move(out));
  }
  return y;
}

}  // namespace sharea::ops
