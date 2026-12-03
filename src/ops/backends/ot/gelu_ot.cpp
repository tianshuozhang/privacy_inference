// ops/backends/ot/gelu_ot.cpp —— GELU-OT 后端实现（Beaver 多项式求值 M3 版）
// （development-plan.md §6.4-1；协议/系数/定点管线推导见 gelu_ot.h 头注）
#include "ops/backends/ot/gelu_ot.h"

#include <cstring>
#include <utility>
#include <vector>

#include "registry/backend.h"  // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "runtime/channel.h"
#include "share/arithmetic.h"
#include "share/triple.h"
#include "share/truncation.h"
#include "utils/secure_wipe.h"
#define SCL_TRYN2(decl, expr) auto scl_try_result_2_ = (expr); if (scl_try_result_2_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_2_.error()); } decl = std::move(scl_try_result_2_).value()
#define SCL_TRYN3(decl, expr) auto scl_try_result_3_ = (expr); if (scl_try_result_3_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_3_.error()); } decl = std::move(scl_try_result_3_).value()
#define SCL_TRYN4(decl, expr) auto scl_try_result_4_ = (expr); if (scl_try_result_4_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_4_.error()); } decl = std::move(scl_try_result_4_).value()
#define SCL_TRYN5(decl, expr) auto scl_try_result_5_ = (expr); if (scl_try_result_5_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_5_.error()); } decl = std::move(scl_try_result_5_).value()
#define SCL_TRYN6(decl, expr) auto scl_try_result_6_ = (expr); if (scl_try_result_6_.is_err()) { return ::sharea::scl_try_detail::forward_err(scl_try_result_6_.error()); } decl = std::move(scl_try_result_6_).value()


namespace sharea::ops::backends {

namespace {

// ---- 管线常量（头注推导的量化落地；Python 拟合值，见 gelu_ot.h 系数表） ----

// 多项式求值 scale SS = 20（头注步骤 2-5 的精度位）。
constexpr unsigned kGeluScaleH = 20;

// 输入 scale s = 14（M3 固定；kDefaultScale 同值——PartyCtx.scale 校验后使用）。
constexpr unsigned kGeluScaleIn = 14;

// Clenshaw 步数（Chebyshev deg 12 → 12 次递推乘法 + 1 次收尾乘法）。
constexpr int kGeluClenshawSteps = 12;

// Beaver 乘法总批数/元素：1（x·x）+ 12（Clenshaw）+ 1（收尾 v·b_1）= 14。
constexpr int kGeluMulBatches = 1 + kGeluClenshawSteps + 1;

// Chebyshev 系数 c_0..c_12（scale 20 量化；数值与推导见 gelu_ot.h 系数表）。
// 有符号补码值——环参与运算前转 uint64（环表示，SCL_WRAPAROUND 语义）。
constexpr std::int64_t kGeluChebCoefs[13] = {
    3948500, 2774081, -612676, 275215, -143398, 75065, -37524,
    17569,   -7707,   3159,    -1241,   439,     -161,
};

// v = w/18 − 1 的换算常数 K（scale 26）：v_int = trunc(w14·K, 20) − 2^20。
// K = round(2^26/18) = 3728270（公开常数——v 是 w 的仿射公开变换，本地 free；
// 量化校验：w = 36（x=6 域端）时 v_int = 2097151 − 2^20 = 2^20 − 1，即
// v = 1 − 2^-20——1 ulp 截断差，域端精确）。
constexpr std::uint64_t kGeluVK = 3728270;

// 序列化：uint64 数组 -> 字节 Buffer（小端平台；与 matmul_ot.cpp 同注记）。
Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

// 反序列化：长度校验 + 拷出（失败 true/false，调用方转 kChannelClosed）。
bool from_bytes(const Buffer& buf, std::uint64_t* out, std::size_t n) {
  if (buf.size() != n * sizeof(std::uint64_t)) {
    return false;
  }
  std::memcpy(out, buf.data(), n * sizeof(std::uint64_t));
  return true;
}

// ---- 逐元素 Beaver 乘法批（参 relu_fss.cpp 步骤 4 的段写法） ----
//
// 输入：x/y 的本方份额（各 n 元素；环值）；triple 段（a/b/c 各 n 元素，
// share/triple.h 布局 [A(n); B(n); C(n)]）。
// 输出：z = x·y 的本方份额（n 元素；环积原值——scale 为两输入 scale 之和，
// 重缩放归调用方 trunc_share）。
// 帧序：一次乘法 e 帧 + f 帧互发（双方对称先 send 后 recv——与 relu_fss
// 的 Beaver 段同模式，无死锁）。
// 秘密数据：中间 e/f 为 Beaver 标准公开值（协议设计公开量——Beaver 的 e/f
// 公开是协议语义），以环 uint64 直传；份额载荷循环直线无分支（SCL_CT_PUB 语义
// 同 truncation.h 注记）。
Status beaver_mul_batch(IChannel& ch, const std::uint64_t* x, const std::uint64_t* y,
                        const std::uint64_t* a, const std::uint64_t* b,
                        const std::uint64_t* c, bool is_p0, std::uint64_t* z,
                        std::size_t n) {
  // e = x − A；f = y − B（本地环运算）。
  SecretVec e(n), f(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕（development-plan §2.1）。
    e[i] = x[i] - a[i];
    f[i] = y[i] - b[i];
  }
  // 互发 (e_i, f_i)（Beaver 标准公开交换；双方对称先 send 后 recv）。
  ch.send(to_bytes(e.data(), n));
  ch.send(to_bytes(f.data(), n));
  Result<Buffer> pe = ch.recv();
  if (pe.is_err()) {
    return Status::err(pe.error());
  }
  Result<Buffer> pf = ch.recv();
  if (pf.is_err()) {
    return Status::err(pf.error());
  }
  SecretVec e_peer(n), f_peer(n);
  if (!from_bytes(pe.value(), e_peer.data(), n) ||
      !from_bytes(pf.value(), f_peer.data(), n)) {
    // 长度是公开元数据（§4.8）。
    return Status::err({SclErrorCode::kChannelClosed, "gelu-ot online: beaver frame mismatch"});
  }
  // 公开重构：e = x − A、f = y − B。
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构），有意环绕。
    e[i] += e_peer[i];
    f[i] += f_peer[i];
  }
  // <z>_i = <C>_i + e·<y>_i + f·<x>_i − i·e·f（Beaver 重整；正确性见 triple.h）。
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘加（Beaver 重整），有意环绕。
    std::uint64_t acc = c[i];
    acc += e[i] * y[i];
    acc += f[i] * x[i];
    if (is_p0) {
      // SCL_WRAPAROUND: 环减法（公开积份额化归 P0），有意环绕。
      acc -= e[i] * f[i];
    }
    z[i] = acc;
  }
  return Status::ok();
}

}  // namespace

Status GeluOtBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "gelu-ot bind: null params"});
  }
  // params -> const std::uint32_t*（元素数 n；与 relu_fss/relu_gc 后端同约定：
  // 壳以裸 uint32 指针传 n，bind 内拷贝）。
  const auto* p = static_cast<const std::uint32_t*>(params);
  if (*p == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "gelu-ot bind: zero n"});
  }
  m_n = *p;
  return Status::ok();
}

Status GeluOtBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_n == 0) {
    return Status::err({SclErrorCode::kUnsupported, "gelu-ot offline: not bound"});
  }
  m_scale = ctx.scale();
  // 池预检（延迟语义同 matmul-ot）：库存不足 online 首报 shortage。
  // trunc 物料按截断量 s 分型（trunc_material_type(s)，池化键含 s）：
  //   s=14 ×1（x·x 重缩放）；s=20 ×14（K 乘 1 + Clenshaw 12 + 收尾 1）；
  //   s=1 ×1（G 半幅）——预检仅 triple 键（trunc 各型同 shape 检查省略，
  //   offline 与入池次序由部署方编排，同 matmul-ot 注记）。
  (void)pool.stock(sharea::share::triple_material_type(), sharea::share::triple_shape(m_n));
  return Status::ok();
}

Result<std::vector<Share>> GeluOtBackend::online(PartyCtx& ctx, const InputArg* args,
                                                 std::size_t n) {
  if (m_n == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "gelu-ot online: not bound"});
  }
  if (n != 1 || args == nullptr || args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "gelu-ot online: expects 1 kShare input"});
  }
  if (ctx.scale() != kGeluScaleIn) {
    // 输入 scale 契约（头注定点管线按 s=14 记账；其余 s 未标定——显式拒绝）。
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "gelu-ot online: scale must be 14 (M3 contract)"});
  }
  // VerifySession 入口钩位（M4 注入点；错误透传）。
  Status vb = m_verify.begin_online(ctx);
  if (vb.is_err()) {
    return Result<std::vector<Share>>::err(vb.error());
  }

  // SCL_TRY 解包（本函数多处 Result 解包；SCL_TRY 宏展开的 scl_try_result_
  // 同名重定义——第 2 处起手动解包（matmul_ot.cpp 同模式）。
  SCL_TRY(auto x_share, args[0].share.as_z64_plain());
  const std::size_t ne = m_n;
  const bool is_p0 = (ctx.party_id() == 0);
  IChannel& ch = ctx.channel();

  // ---- 物料 acquire：triple 14 批（acquire 顺序 = 消费顺序，池 FIFO 对账） ----
  // 批序：1（x·x）；2..13（Clenshaw k=12..1）；14（收尾 v·b_1）。
  // trunc 物料在各步 trunc_share 调用内 acquire（类型键含 s：14/20/20…/1）。
  std::vector<MaterialHandle> triples;
  triples.reserve(kGeluMulBatches);
  for (int t = 0; t < kGeluMulBatches; ++t) {
    auto tri = ctx.pool().acquire(sharea::share::triple_material_type(),
                                  sharea::share::triple_shape(ne));
    if (tri.is_err()) {
      return Result<std::vector<Share>>::err(tri.error());
    }
    triples.push_back(std::move(tri.value()));
  }
  const auto triple_span = [&triples, ne](std::size_t idx) {
    const SecretVec& d = triples[idx].data;
    struct Sp {
      const std::uint64_t* a;
      const std::uint64_t* b;
      const std::uint64_t* c;
    } sp{d.data(), d.data() + ne, d.data() + 2 * ne};
    return sp;
  };

  // 中间量（SecretVec：秘密份额，§4.2；各步 scale 记账见头注）：
  SecretVec w(ne);   // 步 1：x² 份额（scale 14）
  SecretVec v(ne);   // 步 2：v 份额（scale 20）
  SecretVec b1(ne);  // Clenshaw b_{k+1}（scale 20）
  SecretVec b2(ne);  // Clenshaw b_{k+2}（scale 20）
  SecretVec e_s(ne); // 步 4：E 份额（scale 20）

  // ---- 步 1：w = trunc(x·x, 14)（Beaver 批 1 + trunc s=14）----
  {
    const auto sp = triple_span(0);
    SecretVec raw(ne);
    Status s = beaver_mul_batch(ch, x_share.data(), x_share.data(), sp.a, sp.b, sp.c,
                                 is_p0, raw.data(), ne);
    if (s.is_err()) {
      return Result<std::vector<Share>>::err(s.error());
    }
    AdditiveShareZ64Plain raw_share(std::move(raw));
    SCL_TRYN2(auto w_share, sharea::share::trunc_share(raw_share, kGeluScaleIn, ctx.party(),
                                                   ctx.pool()));
    for (std::size_t i = 0; i < ne; ++i) {
      w[i] = w_share[i];
    }
  }

  // ---- 步 2：v = trunc(w·K, 20) − 2^20（K 公开常数乘，本地 free）----
  {
    SecretVec wk(ne);
    for (std::size_t i = 0; i < ne; ++i) {
      // SCL_WRAPAROUND: 环乘法（公开常数数乘），有意环绕。
      wk[i] = w[i] * kGeluVK;
    }
    AdditiveShareZ64Plain wk_share(std::move(wk));
    SCL_TRYN3(auto v_share, sharea::share::trunc_share(wk_share, kGeluScaleH, ctx.party(),
                                                  ctx.pool()));
    const std::uint64_t k_one20 = std::uint64_t(1) << kGeluScaleH;
    for (std::size_t i = 0; i < ne; ++i) {
      // SCL_WRAPAROUND: 环减法（v 中心化平移），有意环绕。
      // 常数平移只由 P0 全量承担一次（双方各减 = 双倍平移——M3 复核实测 bug：
      // v 份额和偏差恰 2^20 倍数定位）。
      v[i] = is_p0 ? (v_share[i] - k_one20) : v_share[i];
    }
  }

  // ---- 步 3：Clenshaw 递推（k = 12..1；b_k = c_k + trunc(2v·b_{k+1}, 20) − b_{k+2}）----
  // 初值 b_13 = b_14 = 0；2v 为公开常数乘（本地 free）。triple 批 2..13。
  {
    SecretVec v2(ne);
    for (std::size_t i = 0; i < ne; ++i) {
      // SCL_WRAPAROUND: 环乘法（公开常数 2 数乘），有意环绕。
      v2[i] = v[i] * 2;
    }
    for (std::size_t i = 0; i < ne; ++i) {
      b1[i] = 0;  // b_13 = 0
      b2[i] = 0;  // b_14 = 0
    }
    for (int k = kGeluClenshawSteps; k >= 1; --k) {
      const auto sp = triple_span(static_cast<std::size_t>(kGeluClenshawSteps - k + 1));
      SecretVec raw(ne);
      Status s = beaver_mul_batch(ch, v2.data(), b1.data(), sp.a, sp.b, sp.c, is_p0,
                                  raw.data(), ne);
      if (s.is_err()) {
        return Result<std::vector<Share>>::err(s.error());
      }
      // trunc 20（乘积 scale 40 → scale 20）。
      AdditiveShareZ64Plain raw_share(std::move(raw));
      SCL_TRYN4(auto tb, sharea::share::trunc_share(raw_share, kGeluScaleH, ctx.party(),
                                              ctx.pool()));
      // b_new = c_k + t − b_2；b_2 ← b_1；b_1 ← b_new。
      const std::uint64_t ck_u = static_cast<std::uint64_t>(kGeluChebCoefs[k]);
      for (std::size_t i = 0; i < ne; ++i) {
        // SCL_WRAPAROUND: 环加减法（Clenshaw 递推），有意环绕。
        // 公开常数 c_k 只由 P0 全量加一次（双方各加 = 2c_k——M3 复核同型 bug）。
        const std::uint64_t b_new =
            (is_p0 ? ck_u : 0ull) + tb[i] - b2[i];
        b2[i] = b1[i];
        b1[i] = b_new;
      }
    }
  }

  // ---- 步 4：E = c_0 + trunc(v·b_1, 20) − b_2（收尾乘法，triple 批 14）----
  {
    const auto sp = triple_span(static_cast<std::size_t>(kGeluMulBatches - 1));
    SecretVec raw(ne);
    Status s = beaver_mul_batch(ch, v.data(), b1.data(), sp.a, sp.b, sp.c, is_p0,
                                raw.data(), ne);
    if (s.is_err()) {
      return Result<std::vector<Share>>::err(s.error());
    }
    AdditiveShareZ64Plain raw_share(std::move(raw));
    SCL_TRYN5(auto vbres, sharea::share::trunc_share(raw_share, kGeluScaleH, ctx.party(),
                                                ctx.pool()));
    const std::uint64_t c0_u = static_cast<std::uint64_t>(kGeluChebCoefs[0]);
    for (std::size_t i = 0; i < ne; ++i) {
      // SCL_WRAPAROUND: 环加减法（E 收尾），有意环绕。
      // c_0 公开常数只由 P0 全量加一次（同 Clenshaw c_k 修法）。
      e_s[i] = (is_p0 ? c0_u : 0ull) + vbres[i] - b2[i];
    }
  }

  // ---- 步 5：G = trunc((x ≪ 6) + E, 1)（scale 20 输出；0.5 系数吸收）----
  {
    const std::uint64_t k_up = std::uint64_t(1) << (kGeluScaleH - kGeluScaleIn);
    SecretVec acc(ne);
    for (std::size_t i = 0; i < ne; ++i) {
      // SCL_WRAPAROUND: 环乘加（x 升 scale 后与 E 相加），有意环绕。
      acc[i] = x_share[i] * k_up + e_s[i];
    }
    AdditiveShareZ64Plain acc_share(std::move(acc));
    SCL_TRYN6(auto g, sharea::share::trunc_share(acc_share, 1, ctx.party(), ctx.pool()));
    // VerifySession 出口钩位（M4 注入点；错误透传）。
    Status vf = m_verify.finish_online(ctx);
    if (vf.is_err()) {
      return Result<std::vector<Share>>::err(vf.error());
    }
    std::vector<Share> out;
    out.reserve(1);
    out.push_back(Share(std::move(g)));
    return Result<std::vector<Share>>::ok(std::move(out));
  }
}

BackendMeta GeluOtBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"gelu", "ot"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。数据源：
  // benchmarks/results/bench_transformer.json（gelu ot n=768：
  // online_bytes=540672, online_ns=469316；scl-bench/1.0，NCS aarch64）。
  // comm_online：每元素在线通信 540672/768 = 704 B ÷ 基线 32 B/元素
  // （matmul-ot 64³：131072 B / 4096 x 元素）= 22.0。
  // lat_online：469316 ns ÷ 基准 345150 ns（matmul-ot 64³ online）≈ 1.36
  // （逐元素数值类算子 vs 逐元素环乘算子的时延比；跨形状比较按元素归一）。
  m.cost.comm_online = 22.0;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 1.36;
  m.cost.lat_offline = 0.0;   // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7：SCL_REGISTER_BACKEND 只在 .cpp）----
SCL_REGISTER_BACKEND("gelu", "ot", ::sharea::ops::backends::GeluOtBackend)
