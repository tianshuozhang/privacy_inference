// ops/backends/gc/relu_gc.cpp —— ReLU-GC 后端实现（Millionaires' GC + Beaver）
// （development-plan.md §6.3-5；协议见 relu_gc.h 头注）
//
// ============ 实现简化（测试用途，隐私局限声明） ============
// GC Millionaires' 的严格分离（garbler garble 电路→传 gc→evaluator eval）
// 需在线经 IChannel 传输 GarbledCircuit（rows + labels）——本实现简化为
// "garbler 传 alpha 明文给 evaluator，双方各自 compare_joint"路径：
//   - garbler（P0）持 R 明文（gc 段），构造 alpha1=R+2^63、alpha2=R；
//   - garbler 传 alpha1/alpha2 给 evaluator（**R 公开——泄露 x_u！**
//     w 公开 + R 公开 → x_u = w - R 公开——**仅测试用途，生产不可用**，
//     登记隐私债务，同 DCF M1 债务口径）；
//   - 双方各自 compare_joint(w, alpha) 得 lt（单进程联合——双方同结果）；
//   - d = lt1 - lt2 + r（r 份额化重构——garbler 传 <r>_0）；
//   - d 份额化：evaluator 选 mask，d_1 = d_plain - mask, d_0 = mask。
//
// **正确实现路径（M2+）**：分离 garbler/evaluator——garbler 在线 garble
// 比较电路（持 alpha），传 GarbledCircuit + alpha 的 active label 给
// evaluator（alpha 隐藏在 label 中——evaluator 不知 alpha 明文）；
// evaluator 持 w 的 active label（garbler 传 w label 对，evaluator 按 w bit
// 选——w 公开，garbler 知 w 可直接给 active label），eval 电路得 lt 明文。
// 本路径需 GarbledCircuit 的序列化/传输——M2+ 落地，登记 PROGRESS.md 债务。
#include "ops/backends/gc/relu_gc.h"

#include <cstring>
#include <utility>
#include <vector>

#include "crypto/garble/half_gate.h"
#include "crypto/prg/prg.h"
#include "ops/backends/gc/material_gen.h"  // kGcMaterialWordsPerElem
#include "registry/backend.h"  // SCL_REGISTER_BACKEND
#include "runtime/channel.h"
#include "share/triple.h"

namespace sharea::ops::backends {

namespace {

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

// ReLU-GC 物料布局（与 fss ReluLayout 同结构，gc_words=2 替 dcf_key_words）。
struct ReluGcLayout {
  std::size_t n;
  std::size_t gc_words;
  std::size_t base_r;
  std::size_t base_wrap;
  std::size_t base_a;
  std::size_t base_b;
  std::size_t base_c;
  std::size_t base_gc0;
  std::size_t base_gc1;
  std::size_t total;

  explicit ReluGcLayout(std::size_t n_)
      : n(n_),
        gc_words(kGcMaterialWordsPerElem),
        base_r(0),
        base_wrap(n_),
        base_a(2 * n_),
        base_b(3 * n_),
        base_c(4 * n_),
        base_gc0(5 * n_),
        base_gc1(5 * n_ + n_ * gc_words),
        total(5 * n_ + 2 * (n_ * gc_words)) {}
};

// garble Prg 种子（从 R + i 派生——每元素不同随机流；测试用途）。
sharea::crypto::prg::Prg make_garble_prg(std::uint64_t R_val, std::size_t i) {
  std::uint8_t seed[16];
  std::memcpy(seed, &R_val, sizeof(R_val));
  const std::uint64_t salt = static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
  std::memcpy(seed + 8, &salt, sizeof(salt));
  return sharea::crypto::prg::Prg(seed);
}

}  // namespace

Status ReluGcBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "relu-gc bind: null params"});
  }
  const auto* n = static_cast<const std::uint32_t*>(params);
  if (*n == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "relu-gc bind: zero n"});
  }
  m_n = *n;
  return Status::ok();
}

Status ReluGcBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_n == 0) {
    return Status::err({SclErrorCode::kUnsupported, "relu-gc offline: not bound"});
  }
  m_scale = ctx.scale();
  const ReluGcLayout layout(m_n);
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(layout.total);
  sh.ndim = 1;
  (void)pool.stock(sharea::share::triple_material_type(), sh);
  return Status::ok();
}

Result<std::vector<Share>> ReluGcBackend::online(PartyCtx& ctx, const InputArg* args,
                                                 std::size_t n) {
  if (m_n == 0) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "relu-gc online: not bound"});
  }
  if (n != 1 || args == nullptr || args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "relu-gc online: expects 1 kShare input"});
  }
  SCL_TRY(auto x_share, args[0].share.as_z64_plain());
  const std::size_t ne = m_n;
  const ReluGcLayout layout(ne);

  Shape mat_shape;
  mat_shape.dims[0] = static_cast<std::uint32_t>(layout.total);
  mat_shape.ndim = 1;
  auto material = ctx.pool().acquire(sharea::share::triple_material_type(), mat_shape);
  if (material.is_err()) {
    return Result<std::vector<Share>>::err(material.error());
  }
  const SecretVec& mat = material.value().data;

  const bool is_p0 = (ctx.party_id() == 0);
  IChannel& ch = ctx.channel();

  // ---- 1) w_i = <x>_i + <R>_i；互发 → w 公开 ----
  std::vector<std::uint64_t> w_local(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    w_local[i] = x_share[i] + mat[layout.base_r + i];
  }
  ch.send(to_bytes(w_local.data(), ne));
  Result<Buffer> peer = ch.recv();
  if (peer.is_err()) {
    return Result<std::vector<Share>>::err(peer.error());
  }
  std::vector<std::uint64_t> w(ne);
  if (!from_bytes(peer.value(), w.data(), ne)) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kChannelClosed, "relu-gc online: w frame size mismatch"});
  }
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕。
    w[i] += w_local[i];
  }

  // ---- 2) DReLU 指示 d 的份额 ----
  //   d = [w < α1] − [w < α2] + r；α1 = R+2^63, α2 = R。
  //   garbler（P0）持 R 明文（gc 段 base_gc0）。
  //   通信序（per 元素 i）：
  //     P0 → P1: alpha1, alpha2（2 words）
  //     P0 → P1: <r>_0（1 word，r 的 garbler 份额）
  //     P1 → P0: d_0 = mask（1 word，d 的 garbler 份额）
  //   P1 重构 r = <r>_0 + <r>_1，计算 d_plain = lt1 - lt2 + r，
  //   份额化 d_1 = d_plain - mask, d_0 = mask（传 P0）。
  std::vector<std::uint64_t> d_share(ne);

  // 批量传 alpha + r_share0（P0→P1）。
  if (is_p0) {
    std::vector<std::uint64_t> alpha_r_buf(ne * 3);  // [alpha1, alpha2, r_share0] per elem
    for (std::size_t i = 0; i < ne; ++i) {
      const std::uint64_t R_val = mat[layout.base_gc0 + i * layout.gc_words + 0];
      // SCL_WRAPAROUND: R+2^63 越环回绕即 α1，有意环绕。
      alpha_r_buf[i * 3 + 0] = R_val + (std::uint64_t(1) << 63);  // alpha1
      alpha_r_buf[i * 3 + 1] = R_val;                              // alpha2
      alpha_r_buf[i * 3 + 2] = mat[layout.base_wrap + i];          // <r>_0
    }
    ch.send(to_bytes(alpha_r_buf.data(), ne * 3));
  }

  // P1 收 alpha + r_share0。
  std::vector<std::uint64_t> alpha_r(ne * 3);
  if (!is_p0) {
    Result<Buffer> ar_buf = ch.recv();
    if (ar_buf.is_err()) {
      return Result<std::vector<Share>>::err(ar_buf.error());
    }
    if (!from_bytes(ar_buf.value(), alpha_r.data(), ne * 3)) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kChannelClosed, "relu-gc: alpha_r frame mismatch"});
    }
  }

  // 双方各自 compare_joint（单进程联合——同结果）。
  //   P0 用 R 派生 Prg；P1 用 alpha（=R+2^63 的 alpha2=R）派生同 Prg——
  //   **Prg 一致性**：compare_joint 内 garble 用 Prg，两方需同 Prg 流
  //   （单进程联合 compare_joint 内部一致——但两方各自调 compare_joint，
  //   各自的 Prg 流需相同）。P0 用 R 派生，P1 用 alpha2=R 派生——
  //   **alpha2 = R**，P1 从 alpha_r 取 alpha2 作种子源，与 P0 的 R 一致。
  //   但 compare_joint(a, b) 中 a=w, b=alpha——两方调 compare_joint(w, alpha1)
  //   和 compare_joint(w, alpha2)，alpha 两方一致（P0 传 P1）。
  //   Prg 种子：两方用同 R（= alpha2）派生——P0 用 mat[gc0] 的 R，
  //   P1 用 alpha_r[i*3+1]（alpha2 = R）——一致。

  for (std::size_t i = 0; i < ne; ++i) {
    // 两方一致的 alpha + R（P0 从物料，P1 从 alpha_r）。
    const std::uint64_t alpha1 = is_p0
        ? (mat[layout.base_gc0 + i * layout.gc_words + 0] + (std::uint64_t(1) << 63))
        : alpha_r[i * 3 + 0];
    const std::uint64_t alpha2 = is_p0
        ? mat[layout.base_gc0 + i * layout.gc_words + 0]
        : alpha_r[i * 3 + 1];
    const std::uint64_t R_for_prg = alpha2;  // alpha2 = R（Prg 种子源）

    auto garble_prg = make_garble_prg(R_for_prg, i);
    std::uint8_t lt1;
    Status s1 = sharea::crypto::garble::compare_joint(
        w[i], alpha1, 64, garble_prg, &lt1);
    if (s1.is_err()) {
      return Result<std::vector<Share>>::err(s1.error());
    }
    std::uint8_t lt2;
    Status s2 = sharea::crypto::garble::compare_joint(
        w[i], alpha2, 64, garble_prg, &lt2);
    if (s2.is_err()) {
      return Result<std::vector<Share>>::err(s2.error());
    }

    // r 全值：
    //   P0 持 r 明文（gc 段 base_gc0[i*gc_words+1] = t = [R ≥ 2^63]）。
    //   P1 重构 r = <r>_0（P0 传，在 alpha_r[i*3+2]）+ <r>_1（mat[base_wrap+i]）。
    const std::uint64_t r_full = is_p0
        ? mat[layout.base_gc0 + i * layout.gc_words + 1]                       // r 明文
        : (alpha_r[i * 3 + 2] + mat[layout.base_wrap + i]);                    // <r>_0 + <r>_1
    // SCL_WRAPAROUND: 环加法（P1 重构 r），有意环绕。
    // d_plain = lt1 - lt2 + r。
    // SCL_WRAPAROUND: 环加减法，有意环绕。
    const std::uint64_t d_plain = static_cast<std::uint64_t>(lt1) -
                                  static_cast<std::uint64_t>(lt2) + r_full;

    // 份额化：d_1 = d_plain - mask（P1 持），d_0 = mask（传 P0）。
    //   mask 从物料 <R>_本方 派生（mat[base_r + i]——本方 R 份额）。
    const std::uint64_t mask = mat[layout.base_r + i];
    if (is_p0) {
      // P0 收 d_0 = mask（P1 传）。
      Result<Buffer> d0_buf = ch.recv();
      if (d0_buf.is_err()) {
        return Result<std::vector<Share>>::err(d0_buf.error());
      }
      std::uint64_t d0_val;
      if (!from_bytes(d0_buf.value(), &d0_val, 1)) {
        return Result<std::vector<Share>>::err(
            {SclErrorCode::kChannelClosed, "relu-gc: d0 frame mismatch"});
      }
      // SCL_WRAPAROUND: 环加法（<d>_0 = mask_P1 + <r>_0——但 r 已在 d_plain 中？
      //   不对：d_plain = lt1-lt2+r 含 r 全值。份额化 d_1 = d_plain - mask_P1,
      //   d_0 = mask_P1。两份之和 = d_plain ✓。但 r 的份额化？
      //   **修正**：d 的份额应只含"份额化的 r"——但 d_plain 含 r 全值
      //   （两方都知 r_full——r 重构了）。**r 重构后两方知 r**——
      //   r ∈ {0,1} wrap 位，w 公开后 d = lt1-lt2+r，两方知 d_plain。
      //   **本实现**：两方都知 d_plain（r 重构 + lt 两方同）——
      //   份额化纯为 Beaver 乘法（需 d 的份额）。d_1 = d_plain - mask,
      //   d_0 = mask。**但 mask 两方需一致**——P1 选 mask 传 P0。
      //   **mask 来源**：P1 用 mat[base_r + i]（P1 的 <R>_1）作 mask——
      //   P0 不知 mask，P1 传 d_0 = mask 给 P0。
      d_share[i] = d0_val;  // <d>_0 = mask（P1 传）
    } else {
      // P1: d_1 = d_plain - mask；传 d_0 = mask 给 P0。
      // SCL_WRAPAROUND: 环减法（份额化），有意环绕。
      d_share[i] = d_plain - mask;
      std::uint64_t d0_val = mask;
      ch.send(to_bytes(&d0_val, 1));
    }
  }

  // ---- 3) y = x·d（逐元素 Beaver：e = x−A、f = d−B 公开交换）----
  std::vector<std::uint64_t> e_pub(ne);
  std::vector<std::uint64_t> f_pub(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    e_pub[i] = x_share[i] - mat[layout.base_a + i];
    f_pub[i] = d_share[i] - mat[layout.base_b + i];
  }
  ch.send(to_bytes(e_pub.data(), ne));
  ch.send(to_bytes(f_pub.data(), ne));
  Result<Buffer> pe1 = ch.recv();
  if (pe1.is_err()) {
    return Result<std::vector<Share>>::err(pe1.error());
  }
  Result<Buffer> pe2 = ch.recv();
  if (pe2.is_err()) {
    return Result<std::vector<Share>>::err(pe2.error());
  }
  std::vector<std::uint64_t> e_peer(ne);
  std::vector<std::uint64_t> f_peer(ne);
  if (!from_bytes(pe1.value(), e_peer.data(), ne) ||
      !from_bytes(pe2.value(), f_peer.data(), ne)) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kChannelClosed, "relu-gc online: beaver frame size mismatch"});
  }
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构 e = x−A、f = d−B），有意环绕。
    e_pub[i] += e_peer[i];
    f_pub[i] += f_peer[i];
  }

  // <y>_i = <C>_i + e·<d>_i + f·<x>_i − i·e·f（Beaver）。
  SecretVec y(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    // SCL_WRAPAROUND: 环乘加（Beaver 重整），有意环绕。
    std::uint64_t acc = mat[layout.base_c + i];
    acc += e_pub[i] * d_share[i];
    acc += f_pub[i] * x_share[i];
    if (is_p0) {
      // SCL_WRAPAROUND: 环减法（公开积份额化归 P0），有意环绕。
      acc -= e_pub[i] * f_pub[i];
    }
    y[i] = acc;
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(y))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

BackendMeta ReluGcBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"relu", "gc"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。
  // comm_online：协议推导（在线帧逐帧核算，无实测 JSON——GC 基准数据 M4+ 债务，
  // 如实标注）：每元素 w 帧双向 16 B + alpha_r 帧（P0→P1 单向 24 B）+ d0 帧
  // （P1→P0 单向 8 B）+ e/f 帧双向 16 B = 64 B/元素 ÷ 基线 32 B/元素
  // （matmul-ot 64³，benchmarks/results/matmul_ncs_aarch64.json）= 2.0。
  // lat_online：无实测——compare_joint 逐元素 2 次 64-bit GC 比较（半门
  // garble+eval 软件实现）计算量远高于 fss DCF 之外的路径，系数按下界
  // > relu-fss 9.34（backend.h 基准）如实记 20.0（协议推导下界 + 保守余量；
  // 实测基准接入后按 bench_relu GC 行刷新）。
  m.cost.comm_online = 2.0;
  m.cost.comm_offline = 0.0;  // dealer 模式离线零信道（SCHEMA.md §4-4）
  m.cost.lat_online = 20.0;   // 协议推导待实测（GC 基准 M4+ 债务）
  m.cost.lat_offline = 0.0;   // dealer 物料生成不计入离线时延
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册 ----
SCL_REGISTER_BACKEND("relu", "gc", ::sharea::ops::backends::ReluGcBackend)
