// ops/backends/ot/embedding_ot.cpp —— Embedding-OT 后端实现
// （development-plan.md §6.4-1；协议定稿/正确性证明/物料账单见 embedding_ot.h
// 头注——双 Beaver 行选择：y = Beaver(onehot(x)−λ, T) + Beaver(λ, T)，
// Σ = T[x] 严格成立）。
#include "ops/backends/ot/embedding_ot.h"

#include <cstring>
#include <utility>
#include <vector>

#include "ops/transformer/embedding.h"  // EmbeddingParams（bind 的 params 类型）
#include "registry/backend.h"            // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "registry/material.h"
#include "runtime/channel.h"
#include "share/triple.h"

namespace sharea::ops::backends {

namespace {

// 序列化/反序列化（同 matmul_ot.cpp 注记：小端平台）。
Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

bool from_bytes(const Buffer& buf, std::uint64_t* out, std::size_t n) {
  if (buf.size() != n * sizeof(std::uint64_t)) {
    return false;
  }
  std::memcpy(out, buf.data(), n * sizeof(std::uint64_t));
  return true;
}

// ---- 1×rows × rows×cols 的 Beaver 矩阵积子步（两次调用：Beaver₁/Beaver₂）----
//
// 输入：u（1×rows 秘密向量的本方份额，行主序）；t（rows×cols 的本方消费值
// ——server 明文 / client 全零（<T>_1 = 0 份额化视角））；物料：pool 一份
// triple_matmul_shape(1, rows, cols)（[A(rows); B(rows*cols); C(cols)]）。
// 输出：<u·T>_i（cols 元素；协议见头注正确性证明——Beaver 重整）。
// 通信：e/f 公开交换（1 轮；rows + rows*cols 环元素双向）。
Result<SecretVec> beaver_row_times_table(const std::uint64_t* u, const std::uint64_t* t,
                                         std::size_t rows, std::size_t cols,
                                         PartyCtx& ctx, MaterialPool& pool) {
  auto triple = pool.acquire(sharea::share::triple_material_type(),
                             sharea::share::triple_matmul_shape(1, static_cast<std::uint32_t>(rows),
                                                             static_cast<std::uint32_t>(cols)));
  if (triple.is_err()) {
    return Result<SecretVec>::err(triple.error());
  }
  const SecretVec& tri = triple.value().data;
  const std::uint64_t* a_this = tri.data();                    // <A>（1×rows）
  const std::uint64_t* b_this = tri.data() + rows;             // <B>（rows×cols）
  const std::uint64_t* c_this = tri.data() + rows + rows * cols;  // <C>（1×cols）

  // e（1×rows）= <u>_i − <A>_i；f（rows×cols）= <T>_i − <B>_i（本地）。
  std::vector<std::uint64_t> e(rows);
  std::vector<std::uint64_t> f(rows * cols);
  for (std::size_t j = 0; j < rows; ++j) {
    // SCL_WRAPAROUND: 环减法，有意环绕（development-plan §2.1）。
    e[j] = u[j] - a_this[j];
  }
  for (std::size_t k = 0; k < rows * cols; ++k) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    f[k] = t[k] - b_this[k];
  }

  // 互发 (e, f)（1 轮；双方对称先 send 后 recv——同 matmul_ot 通信序）。
  IChannel& ch = ctx.channel();
  ch.send(to_bytes(e.data(), rows));
  ch.send(to_bytes(f.data(), rows * cols));
  Result<Buffer> pe1 = ch.recv();
  if (pe1.is_err()) {
    return Result<SecretVec>::err(pe1.error());
  }
  Result<Buffer> pe2 = ch.recv();
  if (pe2.is_err()) {
    return Result<SecretVec>::err(pe2.error());
  }
  std::vector<std::uint64_t> e_peer(rows);
  std::vector<std::uint64_t> f_peer(rows * cols);
  if (!from_bytes(pe1.value(), e_peer.data(), rows) ||
      !from_bytes(pe2.value(), f_peer.data(), rows * cols)) {
    // 长度是公开元数据（§4.8）。
    return Result<SecretVec>::err(
        {SclErrorCode::kChannelClosed, "embedding-ot online: peer frame size mismatch"});
  }
  // 公开重构：e = u − A、f = T − B。
  for (std::size_t j = 0; j < rows; ++j) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    e[j] += e_peer[j];
  }
  for (std::size_t k = 0; k < rows * cols; ++k) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    f[k] += f_peer[k];
  }

  // Beaver 重整（1×rows · rows×cols → 1×cols，逐输出列 j）：
  //   <y>_[j] = <C>_[j] + Σ_k e[k]·<T>_[k,j] + Σ_k <u>_[k]·f[k,j] − i·Σ_k e[k]·f[k,j]
  const bool is_p0 = (ctx.party_id() == 0);
  SecretVec out(cols);
  for (std::size_t j = 0; j < cols; ++j) {
    std::uint64_t acc = c_this[j];
    std::uint64_t ef = 0;
    for (std::size_t k = 0; k < rows; ++k) {
      // SCL_WRAPAROUND: 环乘加（公开×份额/公开×公开的本地积），有意环绕。
      acc += e[k] * t[k * cols + j];
      acc += u[k] * f[k * cols + j];
      ef += e[k] * f[k * cols + j];
    }
    if (is_p0) {
      // SCL_WRAPAROUND: 环减法（公开积份额化归 P0），有意环绕。
      acc -= ef;
    }
    out[j] = acc;
  }
  return Result<SecretVec>::ok(std::move(out));
}

}  // namespace

MaterialTypeId embedding_rmask_material_type() {
  // 幂等注册（registry/material.h 契约；对齐 trunc_material_type 的 cpp
  // 定义模式——注册名 kEmbeddingRmaskMaterialName 在本后端头）。
  return register_material_type(kEmbeddingRmaskMaterialName);
}

Status EmbeddingOtBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "embedding-ot bind: null params"});
  }
  const auto* p = static_cast<const EmbeddingParams*>(params);
  if (p->rows == 0 || p->cols == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "embedding-ot bind: zero dimension"});
  }
  m_rows = p->rows;
  m_cols = p->cols;
  return Status::ok();
}

Status EmbeddingOtBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_rows == 0) {
    return Status::err({SclErrorCode::kUnsupported, "embedding-ot offline: not bound"});
  }
  m_scale = ctx.scale();
  // 池预检（延迟语义同 matmul-ot；物料账单见 embedding_ot.h 头注：
  // rmask shape=(rows,) ×1 + triple_matmul_shape(1, rows, cols) ×2）。
  (void)pool.stock(embedding_rmask_material_type(), embedding_rmask_shape(m_rows));
  (void)pool.stock(sharea::share::triple_material_type(),
                   sharea::share::triple_matmul_shape(1, m_rows, m_cols));
  return Status::ok();
}

Result<std::vector<Share>> EmbeddingOtBackend::online(PartyCtx& ctx, const InputArg* args,
                                                     std::size_t n) {
  if (m_rows == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "embedding-ot online: not bound"});
  }
  if (n != 2 || args == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "embedding-ot online: expects 2 inputs"});
  }
  const std::size_t rows = m_rows;
  const std::size_t cols = m_cols;
  const bool is_server = ctx.is_server();

  // VerifySession online 入口钩位（M3 直通；M4 校验注入点——接入契约见
  // ops/verify_session.h 头注）。
  Status vb = m_verify.begin_online(ctx);
  if (vb.is_err()) {
    return Result<std::vector<Share>>::err(vb.error());
  }

  // ---- 输入形态展开（分支于公开元数据 kind/角色，SCL_CT_PUB）----
  // x：client 侧 kLocalPlain 单标量（client 输入明文持有——协议核心：x 明文
  // 仅在 client 本地的 u' 份额构造中出现，绝不上信道）；server 侧 kShare
  // 1 元素零份额占位（x 对 server 不可知）。**server 侧 kLocalPlain x
  // 显式拒绝**（编排错误——P2）。
  std::uint64_t x_plain = 0;
  bool has_x_plain = false;
  if (args[0].kind == InputKind::kLocalPlain) {
    if (is_server) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInvalidArgument, "embedding-ot online: LocalPlain x on server"});
    }
    if (args[0].plain_len != 1) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kShapeMismatch, "embedding-ot online: x must be scalar"});
    }
    x_plain = args[0].plain[0];
    // 值域校验（公开参数域 rows；错误信息不含 x 值，§4.8）。
    if (x_plain >= rows) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInvalidArgument, "embedding-ot online: token id out of range"});
    }
    has_x_plain = true;
  } else if (args[0].kind == InputKind::kShare) {
    // 占位零份额仅 **server 侧**合法（x 的 one-hot 协议输入由 client 的 u'
    // 构造——server 侧 u' = −<λ>_0 与 x 无关，见头注协议定稿）；client 侧
    // x 传 kShare 是语义错误（client 持有明文 x 却份额化——one-hot 项缺失，
    // Σ<u'> 无 onehot(x)，输出必错）——显式拒绝（P2）。
    if (!is_server) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInvalidArgument, "embedding-ot online: Share x on client"});
    }
  } else {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "embedding-ot online: bad x input kind"});
  }

  // T：server 侧 kLocalPlain rows*cols（**client 侧 kLocalPlain T 显式拒绝**：
  // client 不持词表——P2）；client 侧 kShare 占位（<T>_1 = 0 份额化视角）。
  const std::uint64_t* t_this = nullptr;
  std::vector<std::uint64_t> t_zero(rows * cols, 0);  // client 占位（全零）
  if (args[1].kind == InputKind::kLocalPlain) {
    if (!is_server) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInvalidArgument, "embedding-ot online: LocalPlain T on client"});
    }
    if (args[1].plain_len != rows * cols) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kShapeMismatch, "embedding-ot online: T must be rows*cols"});
    }
    t_this = args[1].plain;
  } else if (args[1].kind == InputKind::kShare) {
    t_this = t_zero.data();  // client：<T>_1 = 0（Beaver 的 f 侧对齐）
  } else {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "embedding-ot online: bad T input kind"});
  }

  // ---- 1) rmask 物料：<λ>_本方（rows）----
  auto rmask = ctx.pool().acquire(embedding_rmask_material_type(),
                                  embedding_rmask_shape(m_rows));
  if (rmask.is_err()) {
    return Result<std::vector<Share>>::err(rmask.error());
  }
  const SecretVec& lambda_this = rmask.value().data;  // <λ>_本方（rows）

  // ---- 2) u' = onehot(x) − λ 的份额构造（零信道；头注协议定稿步骤 1）----
  // server：<u'>_0 = 0 − <λ>_0；client：<u'>_1 = onehot(x) − <λ>_1。
  // Σ<u'> = onehot(x) − λ ✓（onehot 项仅 client 本地——x 明文不上信道）。
  std::vector<std::uint64_t> u_prime(rows);
  for (std::size_t j = 0; j < rows; ++j) {
    // SCL_WRAPAROUND: 环减法（one-hot 份额构造），有意环绕。
    u_prime[j] = 0 - lambda_this[j];
    if (!is_server && has_x_plain) {
      if (j == static_cast<std::size_t>(x_plain)) {
        // SCL_WRAPAROUND: 环加法（明文 one-hot 项），有意环绕。
        u_prime[j] += 1;
      }
    }
  }

  // ---- 3) Beaver₁：a = u'（秘密）× T ----
  SCL_TRY(auto g1, beaver_row_times_table(u_prime.data(), t_this, rows, cols, ctx, ctx.pool()));
  // 第二处 Result 解包手动（宏展开 scl_try_result_ 同名——truncation.cpp 先例）。

  // ---- 4) Beaver₂：a = λ（秘密）× T ----
  // λ 的本方份额即物料 data（λ 消费视角：<λ>_i 直接作 Beaver 的 a 侧份额）。
  auto g2_result = beaver_row_times_table(lambda_this.data(), t_this, rows, cols, ctx, ctx.pool());
  if (g2_result.is_err()) {
    return Result<std::vector<Share>>::err(g2_result.error());
  }
  SecretVec& g2 = g2_result.value();

  // ---- 5) <y>_i = <u'·T>_i + <λ·T>_i（本地环加；头注正确性证明：
  //   Σ<y> = (onehot(x) − λ)·T + λ·T = T[x] ✓）----
  SecretVec y(cols);
  for (std::size_t j = 0; j < cols; ++j) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    y[j] = g1[j] + g2[j];
  }

  // VerifySession online 出口钩位（M3 直通）。
  Status vf = m_verify.finish_online(ctx);
  if (vf.is_err()) {
    return Result<std::vector<Share>>::err(vf.error());
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(y))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

BackendMeta EmbeddingOtBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"embedding", "ot"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。数据源：
  // benchmarks/results/bench_transformer.json（embedding ot 1000x768：
  // online_bytes=24608000, online_ns=22306940；scl-bench/1.0，NCS aarch64）。
  // comm_online：每元素 24608000/(1000·768) = 32.04 B ÷ 基线 32 B/元素
  // （matmul-ot 64³）≈ 1.0（每输出元素 1 Beaver 帧行选择，与 matmul-ot
  // 每 x 元素通信同量级）。
  // lat_online：22306940 ns ÷ 基准 345150 ns（matmul-ot 64³ online）≈ 64.6
  // （形状 768000 元素 >> 4096；逐元素时延略高于纯环乘）。
  m.cost.comm_online = 1.0;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 64.6;
  m.cost.lat_offline = 0.0;   // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7：SCL_REGISTER_BACKEND 只在 .cpp）----
SCL_REGISTER_BACKEND("embedding", "ot", ::sharea::ops::backends::EmbeddingOtBackend)
