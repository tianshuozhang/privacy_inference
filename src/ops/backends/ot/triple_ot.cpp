// ops/backends/ot/triple_ot.cpp —— IKNP 交互式 Beaver triple 生成实现
// （M4+ 债务接线；协议推导见 triple_ot.h 头注）。
//
// ============ 协议（Gilboa 乘法 × 交叉项分解；128 OT/元素） ============
// 目标：c0 + c1 ≡ (a0+a1)·(b0+b1)（mod 2^64）。P0 持 (a0,b0)、P1 持 (a1,b1)。
// 分解：g = a0b0 + a0b1 + a1b0 + a1b1：
//   a0b0：P0 本地可算；a1b1：P1 本地可算；
//   X1 = a0·b1：P0 作 IKNP receiver（choice = a0 的 64 位）、P1 作 sender
//     （msgs 按 b1：OT_j 的 msgs1 = R_j ⊕ (b1<<j)）；
//   X2 = a1·b0：P1 作 receiver（choice = a1 位）、P0 作 sender（按 b0）。
// Gilboa 帧内 64-OT/元素：sender R_j 随机（64bit），
//   msgs0 = R_j、msgs1 = R_j ⊕ (x_i << j)；receiver 按 choice bit 得
//   rcv_j = choice_j ? (x<<j ⊕ R_j) : R_j ⇒ Σ_j rcv_j = x·mul ⊕ ΣR；
//   sender 侧 ΣR（本地生成）——双方各持 X 的加法掩蔽份额对：
//   v_r + v_s = X，v_r = Σrcv、v_s = ΣR？——**环加符号**：v_r = Σ_j rcv_j、
//   v_s = −Σ_j R_j ⇒ v_r + v_s = Σ_j choice_j·(x<<j) ⊕ 修正——
//   **异或/加法混用错误源头**（DCF 教训）：统一**环加版 Gilboa**：
//   msgs0 = R_j、msgs1 = R_j + (x_i<<j)（环加非异或！）⇒
//   rcv_j = R_j + choice_j·(x_i<<j) ⇒ v_r = Σ_j rcv_j = ΣR + x·mul；
//   sender 持 ΣR ⇒ v_s = −ΣR（取负成份额对）⇒ v_r + v_s = x·mul ✓
//   （全环加，无异或——与 dealer 版语义同构）。
// triple 组装：
//   P0: c0 = a0b0 + v1r + v2s（v1r = X1 的 receiver 份额、
//        v2s = X2 的 sender 份额 = −ΣR2）
//   P1: c1 = a1b1 + v1s + v2r（对称）——和恰 = g ✓
#include "ops/backends/ot/triple_ot.h"

#include <cstring>
#include <vector>

#include "crypto/ot/base_ot.h"
#include "crypto/ot/iknp.h"
#include "runtime/channel.h"
#include "share/triple.h"
#include "utils/secure_wipe.h"

namespace sharea::ops::backends {

namespace {

using sharea::crypto::ot::IknpReceiver;
using sharea::crypto::ot::IknpSender;
using sharea::crypto::ot::kIknpKappa;
using sharea::crypto::ot::kIknpMsgBytes;
using sharea::crypto::ot::kKosCheckFrameBytes;
using sharea::crypto::ot::kKosCheckRows;
using sharea::crypto::ot::kNpDhFieldBytes;

Buffer to_bytes(const void* p, std::size_t n) {
  Buffer b(n);
  std::memcpy(b.data(), p, n);
  return b;
}

// 从 Buffer 拷出定长帧。
bool from_bytes(const Buffer& b, void* out, std::size_t n) {
  if (b.size() != n) {
    return false;
  }
  std::memcpy(out, b.data(), n);
  return true;
}

// u64 → 16B 帧（LE，高 8B 零）。
void pack_u64(std::uint8_t* f16, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    f16[i] = static_cast<std::uint8_t>(v >> (8 * i));
    f16[8 + i] = 0;
  }
}
std::uint64_t unpack_u64(const std::uint8_t* f16) {
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) {
    v = (v << 8) | f16[i];
  }
  return v;
}

// ---- 单 phase 网络执行（帧序照 iknp_joint_ot；对称角色）----
// me_sender：本方角色。sender：x（被乘数 n 元素）+ prg（R_j）；
// receiver：mul（乘数 n 元素，choice=64 位/元素）。
// 输出 v_share（n 元素）：receiver 侧 = Σrcv_j（= ΣR + x·mul）；
//   sender 侧 = −ΣR_j（环加份额对的 sender 半）。
Status run_gilboa_phase(IChannel& ch, bool me_sender, std::size_t n,
                        const std::uint64_t* x_or_mul,
                        sharea::crypto::prg::Prg& prg,
                        std::uint64_t* v_share) {
  const std::size_t num_ot = 64 * n;
  const std::size_t mprime = num_ot + kKosCheckRows;
  const std::size_t col_len = (mprime + 7) / 8;

  std::vector<std::uint8_t> c_frame(kIknpKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kIknpKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kIknpKappa * 2 * col_len);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kKosCheckFrameBytes);
  std::vector<std::uint8_t> y_frame(num_ot * 2 * kIknpMsgBytes);
  std::vector<std::uint8_t> out_mb(num_ot * kIknpMsgBytes);

  // 角色侧预组装（sender：msgs 对 + ΣR 记账；receiver：choices）。
  std::vector<std::uint8_t> msgs0(num_ot * kIknpMsgBytes);
  std::vector<std::uint8_t> msgs1(num_ot * kIknpMsgBytes);
  std::vector<std::uint8_t> choices(num_ot);
  std::vector<std::uint64_t> r_sum(n, 0);

  if (me_sender) {
    // R_j 随机（prg）；msgs0 = R_j、msgs1 = R_j + (x_i << j)（环加版）。
    std::vector<std::uint64_t> r_j(num_ot);
    prg.fill(r_j.data(), num_ot);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < 64; ++j) {
        const std::size_t ot = i * 64 + j;
        // SCL_WRAPAROUND: 环加/移位（Gilboa 环加版 msgs 构造），有意环绕。
        const std::uint64_t m1 = r_j[ot] + (x_or_mul[i] << j);
        pack_u64(&msgs0[ot * kIknpMsgBytes], r_j[ot]);
        pack_u64(&msgs1[ot * kIknpMsgBytes], m1);
        // SCL_WRAPAROUND: 环加（sender 侧 ΣR 记账），有意环绕。
        r_sum[i] += r_j[ot];
      }
    }
    secure_zero(r_j.data(), r_j.size() * sizeof(std::uint64_t));
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < 64; ++j) {
        choices[i * 64 + j] = static_cast<std::uint8_t>((x_or_mul[i] >> j) & 1u);
      }
    }
  }

  Status st = Status::ok();
  IknpReceiver receiver;
  IknpSender sender;
  // 帧序（receiver 先发 c；与 iknp_joint_ot 完全一致；双方角色对称交替）：
  //   r.send(c)   s.recv(c)
  //   s.send(pk)  r.recv(pk)
  //   r.send(e)   s.recv(e)
  //   s.send(chi) r.recv(chi)
  //   r.send(chk) s.recv(chk)
  //   s.send(y)   r.recv(y)
  if (me_sender) {
    Result<Buffer> f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), c_frame.data(), c_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "gilboa: c frame size"});
    }
    st = sender.base_ot_step1(c_frame.data(), num_ot, pk_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(pk_frame.data(), pk_frame.size()));
    f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), e_frame.data(), e_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "gilboa: e frame size"});
    }
    st = sender.base_ot_step2(e_frame.data());
    if (st.is_err()) return st;
    st = sender.kos_make_chi(chi_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(chi_frame.data(), chi_frame.size()));
    f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), check_frame.data(), check_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "gilboa: check frame size"});
    }
    st = sender.kos_verify(check_frame.data());
    if (st.is_err()) return st;
    st = sender.transfer(msgs0.data(), msgs1.data(), y_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(y_frame.data(), y_frame.size()));
    // sender 输出：v_s = −ΣR（n 元素）。
    for (std::size_t i = 0; i < n; ++i) {
      // SCL_WRAPAROUND: 环取负（份额对 sender 半），有意环绕。
      v_share[i] = 0 - r_sum[i];
    }
  } else {
    st = receiver.base_ot_step1(choices.data(), num_ot, c_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(c_frame.data(), c_frame.size()));
    Result<Buffer> f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), pk_frame.data(), pk_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "gilboa: pk frame size"});
    }
    st = receiver.base_ot_step2(pk_frame.data(), e_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(e_frame.data(), e_frame.size()));
    f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), chi_frame.data(), chi_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "gilboa: chi frame size"});
    }
    st = receiver.kos_check(chi_frame.data(), check_frame.data());
    if (st.is_err()) return st;
    ch.send(to_bytes(check_frame.data(), check_frame.size()));
    f = ch.recv();
    if (f.is_err()) return Status::err(f.error());
    if (!from_bytes(f.value(), y_frame.data(), y_frame.size())) {
      return Status::err({SclErrorCode::kChannelClosed, "gilboa: y frame size"});
    }
    st = receiver.open(y_frame.data(), out_mb.data());
    if (st.is_err()) return st;
    // receiver 输出：v_r = Σ_j unpack(rcv_j)（per 元素环加）。
    for (std::size_t i = 0; i < n; ++i) {
      std::uint64_t acc = 0;
      for (std::size_t j = 0; j < 64; ++j) {
        // SCL_WRAPAROUND: 环加（receiver 份额累计），有意环绕。
        acc += unpack_u64(&out_mb[(i * 64 + j) * kIknpMsgBytes]);
      }
      v_share[i] = acc;
    }
  }

  for (auto* buf : {&c_frame, &pk_frame, &e_frame, &chi_frame, &check_frame,
                    &y_frame, &out_mb, &msgs0, &msgs1, &choices}) {
    secure_zero(buf->data(), buf->size());
  }
  return Status::ok();
}

}  // namespace

Result<MaterialHandle> make_triple_pair_iknp(std::size_t n,
                                              sharea::crypto::prg::Prg& prg,
                                              PartyCtx& ctx) {
  if (n == 0) {
    return Result<MaterialHandle>::err(
        {SclErrorCode::kInvalidArgument, "triple_iknp: n == 0"});
  }
  const bool is_p0 = (ctx.party_id() == 0);
  IChannel& ch = ctx.channel();

  // 本方 a/b 份额（prg 随机——dealer 版同分布；share 均匀掩蔽）。
  std::vector<std::uint64_t> a_own(n), b_own(n);
  prg.fill(a_own.data(), n);
  prg.fill(b_own.data(), n);

  // Phase1（X1 = a0·b1）：P0 receiver（choice=a0）、P1 sender（x=b1）。
  std::vector<std::uint64_t> v1(n);
  {
    const bool me_sender = !is_p0;  // P1 是 sender
    const std::uint64_t* x_or_mul = is_p0 ? a_own.data() : b_own.data();
    Status st = run_gilboa_phase(ch, me_sender, n, x_or_mul, prg, v1.data());
    if (st.is_err()) {
      return Result<MaterialHandle>::err(st.error());
    }
  }
  // Phase2（X2 = a1·b0）：P1 receiver（choice=a1）、P0 sender（x=b0）。
  std::vector<std::uint64_t> v2(n);
  {
    const bool me_sender = is_p0;  // P0 是 sender
    const std::uint64_t* x_or_mul = is_p0 ? b_own.data() : a_own.data();
    Status st = run_gilboa_phase(ch, me_sender, n, x_or_mul, prg, v2.data());
    if (st.is_err()) {
      return Result<MaterialHandle>::err(st.error());
    }
  }

  // 本地项 + 组装（a0b0 本地：P0；a1b1：P1）。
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
    // P0：v1 = X1 的 receiver 份额（a0b1 ⊕ΣR 记号——环加版：ΣR1 + a0b1）、
    //      v2 = X2 的 sender 份额（−ΣR2）。
    // P1：v1 = X1 的 sender 份额（−ΣR1）、v2 = X2 的 receiver 份额
    //      （ΣR2 + a1b0）。c_i = local + v1 + v2（和恰 = g ✓）。
    h.data[i] = a_own[i];
    h.data[n + i] = b_own[i];
    h.data[2 * n + i] = local + v1[i] + v2[i];
  }
  // 份额传输缓冲擦除（含秘密派生物）。
  secure_zero(v1.data(), v1.size() * sizeof(std::uint64_t));
  secure_zero(v2.data(), v2.size() * sizeof(std::uint64_t));
  return Result<MaterialHandle>::ok(std::move(h));
}

}  // namespace sharea::ops::backends
