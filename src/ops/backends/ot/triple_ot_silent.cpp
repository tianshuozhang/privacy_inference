// ops/backends/ot/triple_ot_silent.cpp —— Silent OT 直构 triple 实现
// （债务 C 任务 1；协议推导与方案评估见 triple_ot_silent.h 头注——
// raw correlate + 发送端去随机化路线，chosen 模式否定推导亦在彼处。
// 矩阵级推广 make_triple_matmul_silent 的选型分析/熵声明/成本量级
// 亦在该头注"矩阵级推广"节。）
//
// 实现要点：
// - 每相位 = silent_ot_joint_correlate 的五帧离线（两侧手动编排，帧序
//   与该入口逐帧一致）+ 两端本地关联派生 + 单一 ρ 在线帧；
// - receiver 的 a 份额从 64 个随机关联位 r 派生（A_i = Σ_j r_{i·64+j}<<j）
//   ——份额定义反转（choice 不再是秘密输入）是 silent 化的关键一步；
// - ρ_j = u64(x0_j) − u64(x1_j) + (x_i<<j)（sender）；mval_j = u64(pads_j)
//   + r_j·ρ_j（receiver）——x1−x0 项精确对消（推导见头注）；
// - 矩阵版（run_silent_phase_matmul）：同一五帧离线 + 多值 ρ 帧承载
//   （N 列 B 值 × 64MK OT 关联复用——恒等式逐值成立，头注选型分析）；
// - 双方角色对称交替（Phase1/Phase2），帧序 receiver-先发（silent 离线
//   三帧中 receiver 发 C/e/chk、sender 发 PK/χ——每侧收发交错不死锁：
//   同一时刻只有一方在等 recv（顺序执行序列 r.send→s.recv / s.send→
//   r.recv ... 严格交替）✓ 单线程顺序调用也成立——但**生产编排铁律仍为
//   双线程**（PartyCtx 网络通道真实 IO 下顺序跨方不成立）。
#include "ops/backends/ot/triple_ot_silent.h"

#include <utility>

#include <cstring>
#include <vector>

#include "crypto/ot/base_ot.h"
#include "crypto/ot/silent_ot.h"
#include "runtime/channel.h"
#include "share/triple.h"
#include "utils/secure_wipe.h"

namespace sharea::ops::backends {

namespace {

using sharea::crypto::ot::SilentOtReceiver;
using sharea::crypto::ot::SilentOtSender;
using sharea::crypto::ot::kNpDhFieldBytes;
using sharea::crypto::ot::kSilentCheckFrameBytes;
using sharea::crypto::ot::kSilentEFrameBytes;
using sharea::crypto::ot::kSilentKappa;
using sharea::crypto::ot::kSilentMsgBytes;
using sharea::crypto::ot::kSilentCheckRows;
using sharea::crypto::ot::kSilentMaxOt;

Buffer to_bytes(const void* p, std::size_t n) {
  Buffer b(n);
  std::memcpy(b.data(), p, n);
  return b;
}

// 从 Buffer 拷出定长帧（尺寸不符 = 协议对端违约）。
bool from_bytes(const Buffer& b, void* out, std::size_t n) {
  if (b.size() != n) {
    return false;
  }
  std::memcpy(out, b.data(), n);
  return true;
}

// 16B pad 低 8 字节 → u64（LE）。
std::uint64_t pad_low_u64(const std::uint8_t* pad16) noexcept {
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) {
    v = (v << 8) | pad16[i];
  }
  return v;
}

// ---- 单相位网络执行（帧序照 silent_ot_joint_correlate + ρ 帧）----
// 角色：sender 侧持被乘数 x（n 元素，对端 b 份额）；receiver 侧 a 份额
// 由 64n 个随机关联位派生（r 不出本地）。
// 输出：receiver 侧 a_own[n]（派生份额）+ v_r[n]（X 的 receiver 半）；
//       sender 侧 v_s[n]（X 的 sender 半 = −Σ u64(x0)）。
// SCL_CT_ANNOTATE（掩码路径——r_j 秘密仅进乘法/累加，无分支/索引）：
//   sender 侧 x0/x1 是秘密（PRF 输出）但仅进算术；receiver 侧 mval 构造
//   r_j·ρ_j 无 if(r_j)。注：本函数含网络 IO（非纯计算路径），CT 注记
//   覆盖秘密运算段（coding-standard §4.1 掩码路径口径）。
[[nodiscard]] Status run_silent_phase(IChannel& ch, bool me_sender, std::size_t n,
                                      const std::uint64_t* x /* sender 侧 */,
                                      std::uint64_t* a_own /* receiver 侧输出 */,
                                      std::uint64_t* v_share /* 双侧输出 */) {
  const std::size_t num_ot = 64 * n;
  const std::size_t mprime = num_ot + kSilentCheckRows;

  std::vector<std::uint8_t> c_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kSilentEFrameBytes);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kSilentCheckFrameBytes);

  if (me_sender) {
    // ---- sender 侧：x = 被乘数；离线五帧（recv C / send PK / recv e /
    // send χ / recv chk）→ 本地关联对 → ρ 帧。----
    SilentOtSender s;
    Result<Buffer> f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), c_frame.data(), c_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "triple_silent: C frame size"});
    }
    Status st = s.base_ot_step1(c_frame.data(), num_ot, pk_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(pk_frame.data(), pk_frame.size()));
    f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), e_frame.data(), e_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "triple_silent: e frame size"});
    }
    st = s.base_ot_step2(e_frame.data());
    if (st.is_err()) return st;
    st = s.kos_make_chi(chi_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(chi_frame.data(), chi_frame.size()));
    f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), check_frame.data(), check_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "triple_silent: check frame size"});
    }
    st = s.kos_verify(check_frame.data());
    if (st.is_err()) return st;

    // 本地关联对（零通信）：x_frame[j] = (x0_j, x1_j)。
    std::vector<std::uint8_t> x_frame(num_ot * 2 * kSilentMsgBytes);
    st = s.correlation_pads(x_frame.data());
    if (st.is_err()) return st;

    // ρ 帧（唯一在线帧）：ρ_j = u64(x0_j) − u64(x1_j) + (x_i << j)。
    // 掩蔽性：x0−x1 计算（PRF 输出差）；SCL_WRAPAROUND: 环减/移位有意环绕。
    std::vector<std::uint8_t> rho_frame(num_ot * 8);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < 64; ++j) {
        const std::size_t ot = i * 64 + j;
        const std::uint64_t x0 = pad_low_u64(&x_frame[ot * 2 * kSilentMsgBytes]);
        const std::uint64_t x1 = pad_low_u64(&x_frame[ot * 2 * kSilentMsgBytes + kSilentMsgBytes]);
        // SCL_WRAPAROUND: 环减 + 环加（ρ 掩蔽构造），有意环绕。
        const std::uint64_t rho = x0 - x1 + (x[i] << j);
        for (int b = 0; b < 8; ++b) {
          rho_frame[ot * 8 + static_cast<std::size_t>(b)] =
              static_cast<std::uint8_t>(rho >> (8 * b));
        }
      }
    }
    ch.send(to_bytes(rho_frame.data(), rho_frame.size()));

    // sender 份额：v_s[i] = −Σ_j u64(x0_j)（环加份额对 sender 半）。
    for (std::size_t i = 0; i < n; ++i) {
      std::uint64_t acc = 0;
      for (std::size_t j = 0; j < 64; ++j) {
        // SCL_WRAPAROUND: 环加（u64(x0) 累计），有意环绕。
        acc += pad_low_u64(&x_frame[(i * 64 + j) * 2 * kSilentMsgBytes]);
      }
      // SCL_WRAPAROUND: 环取负（份额对 sender 半），有意环绕。
      v_share[i] = 0 - acc;
    }
    for (auto* buf : {&c_frame, &pk_frame, &e_frame, &chi_frame, &check_frame,
                      &x_frame, &rho_frame}) {
      secure_zero(buf->data(), buf->size());
    }
    return Status::ok();
  }

  // ---- receiver 侧：a 份额由 r 派生；离线五帧（send C / recv PK /
  // send e / recv χ / send chk）→ 本地 (r, pads) → recv ρ → mval。----
  SilentOtReceiver r;
  Status st = r.base_ot_step1(num_ot, c_frame.data());
  if (st.is_err()) return st;
  ch.send(to_bytes(c_frame.data(), c_frame.size()));
  Result<Buffer> f = ch.recv();
  if (f.is_err()) return Status::err(f.error());
  if (!from_bytes(f.value(), pk_frame.data(), pk_frame.size())) {
    return Status::err({SclErrorCode::kChannelClosed, "triple_silent: PK frame size"});
  }
  st = r.base_ot_step2(pk_frame.data(), e_frame.data());
  if (st.is_err()) return st;
  ch.send(to_bytes(e_frame.data(), e_frame.size()));
  f = ch.recv();
  if (f.is_err()) return Status::err(f.error());
  if (!from_bytes(f.value(), chi_frame.data(), chi_frame.size())) {
    return Status::err({SclErrorCode::kChannelClosed, "triple_silent: chi frame size"});
  }
  st = r.kos_check(chi_frame.data(), check_frame.data());
  if (st.is_err()) return st;
  ch.send(to_bytes(check_frame.data(), check_frame.size()));

  // 本地关联（零通信）：r_out[j]（字节 0/1）+ pads_out[j]（16B）。
  std::vector<std::uint8_t> r_out(num_ot);
  std::vector<std::uint8_t> pads_out(num_ot * kSilentMsgBytes);
  st = r.correlation_out(r_out.data(), pads_out.data());
  if (st.is_err()) return st;

  // ρ 帧（sender → receiver）。
  std::vector<std::uint8_t> rho_frame(num_ot * 8);
  f = ch.recv();
  if (f.is_err()) return Status::err(f.error());
  if (!from_bytes(f.value(), rho_frame.data(), rho_frame.size())) {
    return Status::err({SclErrorCode::kChannelClosed, "triple_silent: rho frame size"});
  }

  // a 份额派生：A_i = Σ_j r_{i·64+j} << j（r 本地随机 ⟹ A 均匀）。
  for (std::size_t i = 0; i < n; ++i) {
    std::uint64_t a = 0;
    for (std::size_t j = 0; j < 64; ++j) {
      // SCL_WRAPAROUND: 环加/移位（份额位打包），有意环绕。
      a += static_cast<std::uint64_t>(r_out[i * 64 + j] & 1u) << j;
    }
    a_own[i] = a;
  }
  // mval_j = u64(pads_j) + r_j·ρ_j（r 秘密——乘法无分支）；
  // v_r[i] = Σ_j mval_j。
  for (std::size_t i = 0; i < n; ++i) {
    std::uint64_t acc = 0;
    for (std::size_t j = 0; j < 64; ++j) {
      const std::size_t ot = i * 64 + j;
      std::uint64_t rho = 0;
      for (int b = 7; b >= 0; --b) {
        rho = (rho << 8) | rho_frame[ot * 8 + static_cast<std::size_t>(b)];
      }
      const std::uint64_t pad = pad_low_u64(&pads_out[ot * kSilentMsgBytes]);
      // SCL_WRAPAROUND: 环加 + 环乘（mval 构造），有意环绕。
      acc += pad + static_cast<std::uint64_t>(r_out[ot] & 1u) * rho;
    }
    v_share[i] = acc;
  }
  for (auto* buf : {&c_frame, &pk_frame, &e_frame, &chi_frame, &check_frame,
                    &r_out, &pads_out, &rho_frame}) {
    secure_zero(buf->data(), buf->size());
  }
  return Status::ok();
}

// ---- 矩阵版单相位（批次 1 债务；选型分析见 triple_ot_silent.h 头注）----
// 角色：sender 侧持被乘数 x（**B 布局 K×N 行主序**，本方 B 份额——X[i][j] =
// Σ_k A[i][k]·x[k][j]，sender 的 B 行 k 按列 j 消费）；receiver 侧 A 份额
// 由 64·M·K 个随机关联位派生（r 不出本地）。
// 多值 ρ 承载（头注"单 phase 批量矩阵直构"）：ρ 帧 = num_ot × n_vals × 8B，
// 槽 (ot = (i·K+kk)·64+l, j) 的 ρ = x0_ot − x1_ot + (x[kk][j] << l)：
//   - x0−x1 同一 OT 下对全部 j 复用（掩蔽不因多值扩面——头注选型分析）；
//   - 移位值取 **B 行 kk 列 j** 元素（choice 位置 (i,kk) 的关联乘积项
//     A[i][kk]·B[kk][j] 的位分解载体）。
// receiver：v_r[i][j] = Σ_{kk,l} (pad + r·ρ)（(x1−x0) 项逐槽对消——恒等式
// 与 sender 值无关，头注推导）；sender：v_s[i][j] = −Σ_{kk} base[i·K+kk]
// （base[ik] = Σ_l u64(x0)，n_vals 份槽共享同一 x0 基）。
// SCL_CT_ANNOTATE（掩码路径——r 秘密仅进乘法/累加，无分支/索引）；网络
// IO 段的 CT 注记口径与 run_silent_phase 相同（coding-standard §4.1）。
[[nodiscard]] Status run_silent_phase_matmul(
    IChannel& ch, bool me_sender, std::uint32_t m, std::uint32_t k,
    std::uint32_t n, const std::uint64_t* x /* sender 侧：B 布局 K×N 行主序（receiver 侧不读） */,
    std::uint64_t* a_own /* receiver 侧输出：M×K */,
    std::uint64_t* v_share /* 双侧输出：M×N，行主序 */) {
  const std::size_t mk = static_cast<std::size_t>(m) * k;
  const std::size_t num_ot = 64 * mk;
  const std::size_t n_vals = n;
  const std::size_t mprime = num_ot + kSilentCheckRows;

  std::vector<std::uint8_t> c_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kSilentEFrameBytes);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kSilentCheckFrameBytes);

  if (me_sender) {
    // ---- sender 侧：x = 被乘数矩阵（B 布局 K×N 行主序）；离线五帧（与
    // run_silent_phase 逐帧一致）→ 本地关联对 → 多值 ρ 帧。----
    SilentOtSender s;
    Result<Buffer> f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), c_frame.data(), c_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "triple_silent_m: C frame size"});
    }
    Status st = s.base_ot_step1(c_frame.data(), num_ot, pk_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(pk_frame.data(), pk_frame.size()));
    f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), e_frame.data(), e_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "triple_silent_m: e frame size"});
    }
    st = s.base_ot_step2(e_frame.data());
    if (st.is_err()) return st;
    st = s.kos_make_chi(chi_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(chi_frame.data(), chi_frame.size()));
    f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), check_frame.data(), check_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "triple_silent_m: check frame size"});
    }
    st = s.kos_verify(check_frame.data());
    if (st.is_err()) return st;

    // 本地关联对（零通信）：x_frame[j] = (x0_j, x1_j)。
    std::vector<std::uint8_t> x_frame(num_ot * 2 * kSilentMsgBytes);
    st = s.correlation_pads(x_frame.data());
    if (st.is_err()) return st;

    // 多值 ρ 帧：槽 (ot = (i·K+kk)·64+l, j) = x0_ot − x1_ot + (x[kk·N+j] << l)。
    // 掩蔽性与单值版同假设族（头注选型分析：x0−x1 是 PRF 输出差，多值共享
    // 不扩大泄漏面）。
    std::vector<std::uint8_t> rho_frame(num_ot * n_vals * 8);
    for (std::size_t ik = 0; ik < mk; ++ik) {
      const std::size_t kk = ik % k;  // choice 位置 (i,kk) 的 kk（B 行索引）
      for (std::size_t l = 0; l < 64; ++l) {
        const std::size_t ot = ik * 64 + l;
        const std::uint64_t x0 = pad_low_u64(&x_frame[ot * 2 * kSilentMsgBytes]);
        const std::uint64_t x1 = pad_low_u64(&x_frame[ot * 2 * kSilentMsgBytes + kSilentMsgBytes]);
        for (std::size_t j = 0; j < n_vals; ++j) {
          // SCL_WRAPAROUND: 环减 + 环加 + 移位（多值 ρ 掩蔽构造），有意环绕。
          const std::uint64_t rho = x0 - x1 + (x[kk * n_vals + j] << l);
          const std::size_t slot = (ot * n_vals + j) * 8;
          for (int b = 0; b < 8; ++b) {
            rho_frame[slot + static_cast<std::size_t>(b)] =
                static_cast<std::uint8_t>(rho >> (8 * b));
          }
        }
      }
    }
    ch.send(to_bytes(rho_frame.data(), rho_frame.size()));

    // sender 份额基：base[ik] = Σ_l u64(x0_{ik·64+l})（环加；n_vals 份槽
    // 共享同一 x0 基——receiver 侧每槽累入一次 x0）。
    std::vector<std::uint64_t> base(mk);
    for (std::size_t ik = 0; ik < mk; ++ik) {
      std::uint64_t acc = 0;
      for (std::size_t l = 0; l < 64; ++l) {
        // SCL_WRAPAROUND: 环加（u64(x0) 累计），有意环绕。
        acc += pad_low_u64(&x_frame[(ik * 64 + l) * 2 * kSilentMsgBytes]);
      }
      base[ik] = acc;
    }
    // v_s[i][j] = −Σ_{kk} base[i·K+kk]：receiver 每 (i,kk,l,j) 槽累入 x0 一次
    // （v_r 含 Σ_{kk,l} x0），sender 半 = 同一合计的取负（对每个 j 相同——
    // 每槽 x0 基不随 j 变化）。
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n_vals; ++j) {
        std::uint64_t acc = 0;
        for (std::size_t kk = 0; kk < k; ++kk) {
          // SCL_WRAPAROUND: 环加（sender 半组装：base 合计），有意环绕。
          acc += base[i * k + kk];
        }
        // SCL_WRAPAROUND: 环取负（份额对 sender 半），有意环绕。
        v_share[i * n_vals + j] = 0 - acc;
      }
    }
    for (auto* buf : {&c_frame, &pk_frame, &e_frame, &chi_frame, &check_frame,
                      &x_frame, &rho_frame}) {
      secure_zero(buf->data(), buf->size());
    }
    secure_zero(base.data(), base.size() * sizeof(std::uint64_t));
    return Status::ok();
  }

  // ---- receiver 侧：A 份额由 r 派生；离线五帧（与 run_silent_phase 逐帧
  // 一致）→ 本地 (r, pads) → recv 多值 ρ → mval 累计。----
  SilentOtReceiver r;
  Status st = r.base_ot_step1(num_ot, c_frame.data());
  if (st.is_err()) return st;
  ch.send(to_bytes(c_frame.data(), c_frame.size()));
  Result<Buffer> f = ch.recv();
  if (f.is_err()) return Status::err(f.error());
  if (!from_bytes(f.value(), pk_frame.data(), pk_frame.size())) {
    return Status::err({SclErrorCode::kChannelClosed, "triple_silent_m: PK frame size"});
  }
  st = r.base_ot_step2(pk_frame.data(), e_frame.data());
  if (st.is_err()) return st;
  ch.send(to_bytes(e_frame.data(), e_frame.size()));
  f = ch.recv();
  if (f.is_err()) return Status::err(f.error());
  if (!from_bytes(f.value(), chi_frame.data(), chi_frame.size())) {
    return Status::err({SclErrorCode::kChannelClosed, "triple_silent_m: chi frame size"});
  }
  st = r.kos_check(chi_frame.data(), check_frame.data());
  if (st.is_err()) return st;
  ch.send(to_bytes(check_frame.data(), check_frame.size()));

  // 本地关联（零通信）：r_out[j]（字节 0/1）+ pads_out[j]（16B）。
  std::vector<std::uint8_t> r_out(num_ot);
  std::vector<std::uint8_t> pads_out(num_ot * kSilentMsgBytes);
  st = r.correlation_out(r_out.data(), pads_out.data());
  if (st.is_err()) return st;

  // 多值 ρ 帧（sender → receiver）：num_ot × n_vals × 8B。
  std::vector<std::uint8_t> rho_frame(num_ot * n_vals * 8);
  f = ch.recv();
  if (f.is_err()) return Status::err(f.error());
  if (!from_bytes(f.value(), rho_frame.data(), rho_frame.size())) {
    return Status::err({SclErrorCode::kChannelClosed, "triple_silent_m: rho frame size"});
  }

  // A 份额派生：A[ik] = Σ_l r_{ik·64+l} << l（r 本地随机 ⟹ A 均匀）。
  for (std::size_t ik = 0; ik < mk; ++ik) {
    std::uint64_t a = 0;
    for (std::size_t l = 0; l < 64; ++l) {
      // SCL_WRAPAROUND: 环加/移位（份额位打包），有意环绕。
      a += static_cast<std::uint64_t>(r_out[ik * 64 + l] & 1u) << l;
    }
    a_own[ik] = a;
  }
  // v_r[i][j] = Σ_{ik,l} (u64(pads) + r·ρ^{(j)})（r 秘密——乘法无分支）。
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n_vals; ++j) {
      std::uint64_t acc = 0;
      for (std::size_t kk = 0; kk < k; ++kk) {
        const std::size_t ik = i * k + kk;
        for (std::size_t l = 0; l < 64; ++l) {
          const std::size_t ot = ik * 64 + l;
          const std::size_t slot = (ot * n_vals + j) * 8;
          std::uint64_t rho = 0;
          for (int b = 7; b >= 0; --b) {
            rho = (rho << 8) | rho_frame[slot + static_cast<std::size_t>(b)];
          }
          const std::uint64_t pad = pad_low_u64(&pads_out[ot * kSilentMsgBytes]);
          // SCL_WRAPAROUND: 环加 + 环乘（mval 构造），有意环绕。
          acc += pad + static_cast<std::uint64_t>(r_out[ot] & 1u) * rho;
        }
      }
      v_share[i * n_vals + j] = acc;
    }
  }
  for (auto* buf : {&c_frame, &pk_frame, &e_frame, &chi_frame, &check_frame,
                    &r_out, &pads_out, &rho_frame}) {
    secure_zero(buf->data(), buf->size());
  }
  return Status::ok();
}

}  // namespace

Result<MaterialHandle> make_triple_pair_silent(std::size_t n,
                                                sharea::crypto::prg::Prg& prg,
                                                PartyCtx& ctx) {
  if (n == 0) {
    return Result<MaterialHandle>::err(
        {SclErrorCode::kInvalidArgument, "triple_silent: n == 0"});
  }
  if (n > kSilentMaxOt / 64) {
    return Result<MaterialHandle>::err(
        {SclErrorCode::kInvalidArgument, "triple_silent: n over silent guard"});
  }
  const bool is_p0 = (ctx.party_id() == 0);
  IChannel& ch = ctx.channel();

  // P1：b 份额 prg 随机（与 iknp 版同分布）；P0：a 份额由 Phase1 的 r 派生
  // （占位——Phase1 写入）。
  std::vector<std::uint64_t> b_own(n);
  prg.fill(b_own.data(), n);
  std::vector<std::uint64_t> a_own(n, 0);

  // Phase1（X1 = a0·b1）：P1 silent sender（x = b_own = b1）、
  // P0 silent receiver（a0 := 从 64n 随机关联位派生）。
  // P0 的 v1 = X1 的 receiver 份额；P1 的 v1 = sender 份额。
  std::vector<std::uint64_t> v1(n);
  {
    const bool me_sender = !is_p0;  // P1 是 sender
    Status st = run_silent_phase(ch, me_sender, n,
                                 b_own.data(),  // sender 侧 x = b1
                                 a_own.data(),  // receiver 侧 a0 派生输出
                                 v1.data());
    if (st.is_err()) {
      return Result<MaterialHandle>::err(st.error());
    }
  }
  // Phase2（X2 = a1·b0）：P0 silent sender（x = b_own——P0 的 b_own = b0）、
  // P1 silent receiver（a1 := 派生）。
  std::vector<std::uint64_t> a1_own(n, 0);
  std::vector<std::uint64_t> v2(n);
  {
    const bool me_sender = is_p0;  // P0 是 sender
    std::vector<std::uint64_t> a_recv(n, 0);
    Status st = run_silent_phase(ch, me_sender, n,
                                 b_own.data(),  // sender 侧 x = b0
                                 a_recv.data(),  // receiver 侧 a1 派生输出（P1）
                                 v2.data());
    if (st.is_err()) {
      return Result<MaterialHandle>::err(st.error());
    }
    // P1 的 a 份额 = a1；P0 的 a 份额已在 Phase1 派生为 a0。
    if (!is_p0) {
      a_own = std::move(a_recv);  // moved-from 为空——擦除跳过
    } else {
      secure_zero(a_recv.data(), a_recv.size() * sizeof(std::uint64_t));
    }
  }

  // 组装（记号与 make_triple_pair_iknp 同构）：
  //   P0: (a0, b0, c0 = a0·b0 + v1r + v2s)
  //   P1: (a1, b1, c1 = a1·b1 + v1s + v2r)
  // 注：b_own 两侧各自 prg 随机——P0 的 b_own = b0、P1 的 = b1（角色对称，
  // Phase1 P1 发 b1、Phase2 P0 发 b0——各自 b_own 恰各用一次 sender 侧）。
  MaterialHandle h;
  h.type = sharea::share::triple_material_type();
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(n);
  sh.ndim = 1;
  h.shape = sh;
  h.data.resize(3 * n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘加（triple 组装），有意环绕。
    const std::uint64_t local = a_own[i] * b_own[i];
    h.data[i] = a_own[i];
    h.data[n + i] = b_own[i];
    h.data[2 * n + i] = local + v1[i] + v2[i];
  }
  secure_zero(v1.data(), v1.size() * sizeof(std::uint64_t));
  secure_zero(v2.data(), v2.size() * sizeof(std::uint64_t));
  return Result<MaterialHandle>::ok(std::move(h));
}

Result<MaterialHandle> make_triple_matmul_silent(std::uint32_t m, std::uint32_t k,
                                                  std::uint32_t n,
                                                  sharea::crypto::prg::Prg& prg,
                                                  PartyCtx& ctx) {
  if (m == 0 || k == 0 || n == 0) {
    return Result<MaterialHandle>::err(
        {SclErrorCode::kInvalidArgument, "triple_silent_m: zero dimension"});
  }
  const std::size_t mk = static_cast<std::size_t>(m) * k;
  const std::size_t kn = static_cast<std::size_t>(k) * n;
  const std::size_t mn = static_cast<std::size_t>(m) * n;
  if (mk > kSilentMaxOt / 64) {
    return Result<MaterialHandle>::err(
        {SclErrorCode::kInvalidArgument, "triple_silent_m: MK over silent guard"});
  }
  const bool is_p0 = (ctx.party_id() == 0);
  IChannel& ch = ctx.channel();

  // B 份额 prg 随机（K×N 行主序；与 dealer 版 b 同分布）；A 份额由 Phase1
  // 的 r 派生（占位——Phase1 写入）。
  std::vector<std::uint64_t> b_own(kn);
  prg.fill(b_own.data(), kn);
  std::vector<std::uint64_t> a_own(mk, 0);

  // Phase1（X1 = a0·b1 矩阵积）：P1 silent sender（x = b_own = b1，B 布局
  // K×N）、P0 silent receiver（a0 := 从 64·MK 随机关联位派生）。
  // P0 的 v1 = X1 的 receiver 份额；P1 的 v1 = sender 份额。
  std::vector<std::uint64_t> v1(mn);
  {
    const bool me_sender = !is_p0;  // P1 是 sender
    Status st = run_silent_phase_matmul(ch, me_sender, m, k, n,
                                       b_own.data(),  // sender 侧 x = b1（B 布局；receiver 侧不读）
                                       a_own.data(),  // receiver 侧 a0 派生输出
                                       v1.data());
    if (st.is_err()) {
      return Result<MaterialHandle>::err(st.error());
    }
  }
  // Phase2（X2 = a1·b0 矩阵积）：P0 silent sender（x = b_own——P0 的
  // b_own = b0）、P1 silent receiver（a1 := 派生）。
  std::vector<std::uint64_t> v2(mn);
  {
    const bool me_sender = is_p0;  // P0 是 sender
    std::vector<std::uint64_t> a_recv(mk, 0);
    Status st = run_silent_phase_matmul(ch, me_sender, m, k, n,
                                        b_own.data(),  // sender 侧 x = b0（B 布局；receiver 侧不读）
                                        a_recv.data(),  // receiver 侧 a1 派生输出（P1）
                                        v2.data());
    if (st.is_err()) {
      return Result<MaterialHandle>::err(st.error());
    }
    // P1 的 a 份额 = a1；P0 的 a 份额已在 Phase1 派生为 a0。
    if (!is_p0) {
      a_own = std::move(a_recv);  // moved-from 为空——擦除跳过
    } else {
      secure_zero(a_recv.data(), a_recv.size() * sizeof(std::uint64_t));
    }
  }

  // 组装（记号与 make_triple_pair_silent 矩阵化同构）：
  //   P0: c0 = a0·b0(矩阵积) + v1r + v2s；P1: c1 = a1·b1 + v1s + v2r
  // b_own 语义：P0 的 b_own = b0、P1 的 = b1（Phase1 P1 发 b1、Phase2 P0 发
  // b0——各自 b_own 恰各用一次 sender 侧）。
  MaterialHandle h;
  h.type = sharea::share::triple_material_type();
  h.shape = sharea::share::triple_matmul_shape(m, k, n);
  h.data.resize(mk + kn + mn);
  for (std::size_t i = 0; i < mk; ++i) {
    h.data[i] = a_own[i];
  }
  for (std::size_t i = 0; i < kn; ++i) {
    h.data[mk + i] = b_own[i];
  }
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      std::uint64_t local = 0;
      for (std::size_t kk = 0; kk < k; ++kk) {
        // SCL_WRAPAROUND: 环乘加（本地矩阵积 a_own·b_own），有意环绕。
        local += a_own[i * k + kk] * b_own[kk * n + j];
      }
      // SCL_WRAPAROUND: 环加（triple 组装），有意环绕。
      h.data[mk + kn + i * n + j] = local + v1[i * n + j] + v2[i * n + j];
    }
  }
  secure_zero(v1.data(), v1.size() * sizeof(std::uint64_t));
  secure_zero(v2.data(), v2.size() * sizeof(std::uint64_t));
  return Result<MaterialHandle>::ok(std::move(h));
}

}  // namespace sharea::ops::backends
