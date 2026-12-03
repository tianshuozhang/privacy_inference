// ops/backends/poly/poly2.cpp —— 乘法三元组链后端实现（"mul2", "poly"）
// （development-plan.md §6.4-2；协议/完整证明见 poly2.h 头注）
#include "ops/backends/poly/poly2.h"

#include <cstring>
#include <utility>
#include <vector>

#include "registry/backend.h"   // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "registry/material.h"  // register_material_type（type id 幂等注册）
#include "runtime/channel.h"

namespace sharea::ops::backends {

namespace {

// ---- poly2 物料布局（poly2.h poly2_material_shape 的消费侧镜像；
// 生成侧：material_gen.cpp make_poly2_material_pair）----
// 7 段连排：[<A1>; <B1>; <C1>; <B2>; <D>; <E>; <C2'>]（各 n 元素）。
struct Poly2Layout {
  std::size_t n;
  std::size_t base_a1;   // A1
  std::size_t base_b1;   // B1
  std::size_t base_c1;   // C1 = A1·B1
  std::size_t base_b2;   // B2
  std::size_t base_d;    // D  = B1·B2
  std::size_t base_e;    // E  = A1·B2
  std::size_t base_c2;   // C2'= C1·B2 = A1·B1·B2
  std::size_t total;

  explicit Poly2Layout(std::size_t n_)
      : n(n_),
        base_a1(0),
        base_b1(n_),
        base_c1(2 * n_),
        base_b2(3 * n_),
        base_d(4 * n_),
        base_e(5 * n_),
        base_c2(6 * n_),
        total(7 * n_) {}
};

}  // namespace

MaterialTypeId poly2_material_type() {
  // 幂等注册（registry/material.h 契约：重复调用返回同一 id）。
  return register_material_type(kPoly2MaterialName);
}

Status Poly2Backend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "poly2 bind: null params"});
  }
  const auto* n = static_cast<const std::uint32_t*>(params);
  if (*n == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "poly2 bind: zero n"});
  }
  m_n = *n;
  return Status::ok();
}

Status Poly2Backend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_n == 0) {
    return Status::err({SclErrorCode::kUnsupported, "poly2 offline: not bound"});
  }
  m_scale = ctx.scale();
  // 池预检（延迟语义同 matmul-ot/relu-fss）：dealer 物料（make_poly2_material_pair
  // 产物）已由 sim/部署侧入池；不足不在此报错——online 首报 kMaterialShortage。
  (void)pool.stock(poly2_material_type(), poly2_material_shape(m_n));
  return Status::ok();
}

Result<std::vector<Share>> Poly2Backend::online(PartyCtx& ctx, const InputArg* args,
                                               std::size_t n) {
  // VerifySession 首钩位（M3 直通零开销；M4 恶意校验注入点——ops/verify_session.h）。
  Status vb = m_verify.begin_online(ctx);
  if (vb.is_err()) {
    return Result<std::vector<Share>>::err(vb.error());
  }
  if (m_n == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "poly2 online: not bound"});
  }
  if (n != 3 || args == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "poly2 online: expects 3 inputs (x, y, w)"});
  }
  // 逐输入展开（分支于公开元数据 kind，SCL_CT_PUB）：
  for (std::size_t i = 0; i < 3; ++i) {
    if (args[i].kind != InputKind::kShare) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kUnsupported, "poly2 online: all inputs must be kShare"});
    }
  }
  // SCL_TRY 解包（本函数首处；后两处手动解包——宏展开的 scl_try_result_
  // 同名重定义，matmul_ot.cpp 同模式）。
  SCL_TRY(auto x_share, args[0].share.as_z64_plain());
  auto y_res = args[1].share.as_z64_plain();
  if (y_res.is_err()) {
    return Result<std::vector<Share>>::err(y_res.error());
  }
  auto w_res = args[2].share.as_z64_plain();
  if (w_res.is_err()) {
    return Result<std::vector<Share>>::err(w_res.error());
  }
  const std::uint64_t* y_share = y_res.value().data();
  const std::uint64_t* w_share = w_res.value().data();
  const std::size_t ne = m_n;

  // ---- 1) 物料：7 段关联物料一次 acquire（正确性必需：7 段同源关联——
  // 分开池化会跨物料错配，与 relu-fss 的"整份关联物料"同纪律）----
  auto material = ctx.pool().acquire(poly2_material_type(), poly2_material_shape(ne));
  if (material.is_err()) {
    return Result<std::vector<Share>>::err(material.error());
  }
  const SecretVec& mat = material.value().data;
  const Poly2Layout layout(ne);

  // ---- 2) 本地 e/f（消息只依赖本方输入与物料——无接收依赖，可合并单帧）----
  //   e1_i = <x>_i − <A1>_i；f1_i = <y>_i − <B1>_i；e2_i = <w>_i − <B2>_i。
  std::vector<std::uint64_t> e1(ne);
  std::vector<std::uint64_t> f1(ne);
  std::vector<std::uint64_t> e2(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕（development-plan §2.1）。
    e1[i] = x_share[i] - mat[layout.base_a1 + i];
    f1[i] = y_share[i] - mat[layout.base_b1 + i];
    e2[i] = w_share[i] - mat[layout.base_b2 + i];
  }

  // ---- 3) 单轮交换：一帧 [e1; f1; e2]（3n 元素），双方对称先 send 后 recv ----
  // 帧组装：单次 reserve + memcpy 三段（小端平台，与 matmul_ot.cpp 的
  // to_bytes 同注记；单帧合并发送——"单轮"的实现形式）。
  IChannel& ch = ctx.channel();
  Buffer frame(3 * ne * sizeof(std::uint64_t));
  std::memcpy(frame.data(), e1.data(), ne * sizeof(std::uint64_t));
  std::memcpy(frame.data() + ne * sizeof(std::uint64_t), f1.data(),
              ne * sizeof(std::uint64_t));
  std::memcpy(frame.data() + 2 * ne * sizeof(std::uint64_t), e2.data(),
              ne * sizeof(std::uint64_t));
  ch.send(frame);
  Result<Buffer> peer = ch.recv();
  if (peer.is_err()) {
    return Result<std::vector<Share>>::err(peer.error());
  }
  if (peer.value().size() != 3 * ne * sizeof(std::uint64_t)) {
    // 长度是公开元数据（§4.8）。
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kChannelClosed, "poly2 online: peer frame size mismatch"});
  }
  // 逐段拷出（整帧长度已校验为 3n words；memcpy 按公开长度，非秘密相关分支）。
  std::vector<std::uint64_t> e1_peer(ne), f1_peer(ne), e2_peer(ne);
  std::memcpy(e1_peer.data(), peer.value().data(), ne * sizeof(std::uint64_t));
  std::memcpy(f1_peer.data(), peer.value().data() + ne * sizeof(std::uint64_t),
              ne * sizeof(std::uint64_t));
  std::memcpy(e2_peer.data(), peer.value().data() + 2 * ne * sizeof(std::uint64_t),
              ne * sizeof(std::uint64_t));
  // 公开重构：e1 = x − A1、f1 = y − B1、e2 = w − B2。
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构），有意环绕。
    e1[i] += e1_peer[i];
    f1[i] += f1_peer[i];
    e2[i] += e2_peer[i];
  }

  // ---- 4) 本地合成（头注证明的公式；逐元素）----
  //   <z>_i = <C2'>_i + e2·<C1>_i + (e1e2)·<B1>_i + (f1e2)·<A1>_i
  //         + (e1f1)·<B2>_i + e1·<D>_i + f1·<E>_i + [i=0]·(e1f1e2)
  const bool is_p0 = (ctx.party_id() == 0);
  SecretVec z(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环乘加（公开系数 × 本方份额的本地积），有意环绕。
    std::uint64_t acc = mat[layout.base_c2 + i];
    acc += e2[i] * mat[layout.base_c1 + i];
    acc += (e1[i] * e2[i]) * mat[layout.base_b1 + i];
    acc += (f1[i] * e2[i]) * mat[layout.base_a1 + i];
    acc += (e1[i] * f1[i]) * mat[layout.base_b2 + i];
    acc += e1[i] * mat[layout.base_d + i];
    acc += f1[i] * mat[layout.base_e + i];
    if (is_p0) {
      // SCL_WRAPAROUND: 环加法（纯公开项 e1f1e2 份额化归 P0），有意环绕。
      acc += e1[i] * f1[i] * e2[i];
    }
    z[i] = acc;
  }

  // VerifySession 尾钩位（M3 直通零开销；M4 链尾校验注入点）。
  Status vf = m_verify.finish_online(ctx);
  if (vf.is_err()) {
    return Result<std::vector<Share>>::err(vf.error());
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(z))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

BackendMeta Poly2Backend::meta() const {
  BackendMeta m;
  m.id = BackendId{"mul2", "poly"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。
  // comm_online：协议推导（在线帧逐帧核算，poly2 无独立 bench 驱动——如实标注）：
  // 单轮单帧 [e1;f1;e2] 3n 元素双向 = 3·8·2 = 48 B/元素 ÷ 基线 32 B/元素
  // （matmul-ot 64³，benchmarks/results/matmul_ncs_aarch64.json）= 1.5。
  // lat_online：无实测——单轮单帧（无逐元素交互），时延近 matmul-ot Beaver
  // 帧路径量级，系数记 1.0（协议推导下界；poly_test 微基准接入后刷新）。
  m.cost.comm_online = 1.5;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 1.0;    // 协议推导待实测
  m.cost.lat_offline = 0.0;   // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7：SCL_REGISTER_BACKEND 只在 .cpp）----
SCL_REGISTER_BACKEND("mul2", "poly", ::sharea::ops::backends::Poly2Backend)
