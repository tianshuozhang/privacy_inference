// crypto/ot/iknp.cpp —— IKNP OT 扩展 + KOS 校验实现（development-plan.md §6.1-6）
//
// 协议定稿与推导链见 iknp.h 头注。实现要点：
// - **NP 实例生命周期**：Base OT 跨三步（C → PK → e），NpSender/NpReceiver
//   实例（持秘密 a/r）保存为成员数组 m_np_base（析构统一擦除）；
// - 矩阵布局：T/Q 按行存储（16B/行）；Base OT 列（m'-bit）为 NP payload
//   （col_len = ceil(m'/8) 字节，LSB-first）；
// - H(i, v) = AES_{v}(blk(i))（域分离 0x49 || LE64(i)）；
// - CT（§4.1 掩码路径）：列掩码、transfer、open 标 SCL_CT；选择一律
//   掩码算术（无 if(secret)）。
#include "crypto/ot/iknp.h"

#include <cstring>
#include <vector>

#include "crypto/prg/aes_ref.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::ot {

namespace {

// 单块 AES 后端（§7.2 运行时分发，一次决策——aarch64 → NEON CE；x86 → ref；
// dcf.cpp 同模式）。IKNP 热路径（transfer 的 y 掩码 + open 的解掩码，每 OT
// 两次 H；债务 C 任务 2）：从 ref 查表切分发后端——帧序/协议语义零改动，
// NEON 与 ref 逐块 bit 一致（prg_test 对拍断言覆盖）。
auto g_block_fn = sharea::crypto::prg::select_block_backend();

std::size_t derive_mprime(std::size_t num_ot) noexcept {
  return num_ot + kKosCheckRows;
}

std::size_t derive_col_len(std::size_t mprime) noexcept {
  return (mprime + 7) / 8;
}

// H(i, v16)：AES_{v}(blk(i))（iknp.h 头注公式；经分发后端执行）。
void iknp_mask_hash(std::uint64_t i, const std::uint8_t* v16,
                    std::uint8_t* out16) noexcept {
  namespace prg_ns = sharea::crypto::prg;
  std::uint8_t blk[prg_ns::kAesBlockSize] = {0};
  blk[0] = 0x49;  // 域分离（IKNP）
  for (int b = 0; b < 8; ++b) {
    blk[1 + b] = static_cast<std::uint8_t>(i >> (8 * b));  // LE64
  }
  prg_ns::Aes128RoundKeys rk = prg_ns::Aes128RoundKeys::expand(v16);
  g_block_fn(rk, blk, out16);
  secure_zero(blk, sizeof(blk));
}

// 128-bit 行 XOR（dst ^= src）。
inline void xor16(std::uint8_t* dst, const std::uint8_t* src) noexcept {
  for (std::size_t i = 0; i < 16; ++i) {
    dst[i] = static_cast<std::uint8_t>(dst[i] ^ src[i]);
  }
}

// 字节 XOR（n 字节；a ^= b）。
inline void xor_bytes(std::uint8_t* a, const std::uint8_t* b, std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    a[i] = static_cast<std::uint8_t>(a[i] ^ b[i]);
  }
}

}  // namespace

// ---- IknpSender ----

IknpSender::IknpSender() noexcept = default;

Status IknpSender::base_ot_step1(const std::uint8_t* c_frame, std::size_t num_ot,
                                 std::uint8_t* pk_frame) {
  m_num_ot = num_ot;
  m_mprime = derive_mprime(num_ot);
  m_col_len = derive_col_len(m_mprime);
  // s ←$ {0,1}^κ（Prg；独立 OS 种子流）。
  sharea::crypto::prg::Prg prg;
  m_s.resize(kIknpKappa / 8);
  prg.fill(m_s.data(), 2);  // 16B = 2 个 uint64 字
  // s 的字节视图（get_bit 的 LSB-first 打包按字节）。
  const auto* s_bytes = reinterpret_cast<const std::uint8_t*>(m_s.data());
  // κ 个 NP choice 方实例（PK_j = g^{r_j} · C_j^{s_j}；实例存活到 step2）。
  m_np_base.clear();
  m_np_base.reserve(kIknpKappa);
  for (std::size_t j = 0; j < kIknpKappa; ++j) {
    m_np_base.emplace_back(iknp_detail::get_bit(s_bytes, j));
    Status st = m_np_base.back().recv_step1_make_pk(c_frame + j * kNpDhFieldBytes,
                                                    pk_frame + j * kNpDhFieldBytes);
    if (st.is_err()) {
      return st;
    }
  }
  return Status::ok();
}

// SCL_CT: Base OT 掩码路径（coding-standard §4.1：OT 扩展掩码路径——
// 本方 s 为秘密；e 选择经掩码算术（sel = e0 ^ ((e0^e1)&(-s_j))，无 if(s_j)）。
// 审查要求：无秘密相关分支/索引；s_j 仅进掩码算术。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static Status iknp_sender_base_ot_step2(std::size_t col_len, const std::uint8_t* s16,
                                         std::vector<NpReceiver>& np_base,
                                         const std::uint8_t* e_frame,
                                         sharea::SecretVec& q_rows, std::size_t mprime) {
  // 解每对：m_{s_j} = T_{*,j} ⊕ (s_j·r)（NP 解密在实例内剥 KDF）。
  std::vector<std::uint8_t> sel_buf(col_len);
  q_rows.assign(mprime * 2, 0);  // mprime 行 × 16B = mprime×2 个 uint64 字
  for (std::size_t j = 0; j < kIknpKappa; ++j) {
    const std::uint8_t* e0 = e_frame + j * 2 * col_len;
    const std::uint8_t* e1 = e0 + col_len;
    // s_j 秘密——e 选择的掩码算术（无 if(s_j)，§4.1）。
    const std::uint8_t sj = iknp_detail::get_bit(s16, j);
    const std::uint8_t smask = static_cast<std::uint8_t>(-(sj & 1u));
    for (std::size_t k = 0; k < col_len; ++k) {
      sel_buf[k] = static_cast<std::uint8_t>(e0[k] ^ ((e0[k] ^ e1[k]) & smask));
    }
    // NP 解密（KDF 剥离；实例持 NP 秘密 r_j）：out = m_{s_j}（列）。
    Status st = np_base[j].recv_step2_open(sel_buf.data(), sel_buf.data(), col_len,
                                           sel_buf.data());
    if (st.is_err()) {
      secure_zero(sel_buf.data(), sel_buf.size());
      return st;
    }
    // 列（m'-bit，LSB-first）散到 Q 行存储：bit i of 列 j → Q 行 i 的 bit j。
    auto* q_bytes = reinterpret_cast<std::uint8_t*>(q_rows.data());
    for (std::size_t i = 0; i < mprime; ++i) {
      const std::uint8_t bit =
          static_cast<std::uint8_t>((sel_buf[i >> 3] >> (i & 7)) & 1u);
      // 掩码算术写入（行 i 的字节 j/8、位 j%8——i/j 公开坐标，bit 值秘密）。
      const std::uint8_t cmask = static_cast<std::uint8_t>(1u << (j & 7));
      const std::size_t byte_i = i * kIknpMsgBytes + (j >> 3);
      q_bytes[byte_i] = static_cast<std::uint8_t>(
          (q_bytes[byte_i] & static_cast<std::uint8_t>(~cmask)) |
          (cmask & static_cast<std::uint8_t>(-(bit & 1u))));
    }
    secure_zero(sel_buf.data(), sel_buf.size());
  }
  return Status::ok();
}

Status IknpSender::base_ot_step2(const std::uint8_t* e_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "iknp: base_ot_step1 first"});
  }
  Status st = iknp_sender_base_ot_step2(
      m_col_len, reinterpret_cast<const std::uint8_t*>(m_s.data()), m_np_base, e_frame, m_q,
      m_mprime);
  if (st.is_err()) {
    return st;
  }
  m_have_q = true;
  return Status::ok();
}

Status IknpSender::kos_make_chi(std::uint8_t* chi_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "iknp: base_ot_step1 first"});
  }
  // χ ←$ {0,1}^{m'}（Prg；字节语义 0/1）。
  sharea::crypto::prg::Prg prg;
  sharea::SecretVec words((m_mprime + 63) / 64);
  prg.fill(words.data(), words.size());
  const auto* bits = reinterpret_cast<const std::uint8_t*>(words.data());
  for (std::size_t i = 0; i < m_mprime; ++i) {
    chi_frame[i] = static_cast<std::uint8_t>((bits[i >> 3] >> (i & 7)) & 1u);
  }
  m_chi.assign(chi_frame, chi_frame + m_mprime);
  return Status::ok();
}

Status IknpSender::kos_verify(const std::uint8_t* check_frame) {
  if (!m_have_q) {
    return Status::err({SclErrorCode::kInvalidArgument, "iknp: base_ot_step2 first"});
  }
  // 校验：t_sum ⊕ (r_sum·s) ==? ⊕_{i:χ_i=1} q_i（iknp.h 头注推导）。
  const std::uint8_t* t_sum = check_frame;
  const std::uint8_t r_sum = static_cast<std::uint8_t>(check_frame[kIknpMsgBytes] & 1u);
  std::uint8_t acc[kIknpMsgBytes] = {0};
  for (std::size_t i = 0; i < m_mprime; ++i) {
    // SCL_CT_PUB: χ 公开（帧传输值）；分支于公开值不违规。
    if (m_chi[i] != 0) {
      xor16(acc, reinterpret_cast<const std::uint8_t*>(m_q.data()) +
                     i * kIknpMsgBytes);
    }
  }
  const std::uint8_t rmask = static_cast<std::uint8_t>(-(r_sum & 1u));
  std::uint8_t lhs[kIknpMsgBytes];
  const auto* s_bytes = reinterpret_cast<const std::uint8_t*>(m_s.data());
  for (std::size_t i = 0; i < kIknpMsgBytes; ++i) {
    lhs[i] = static_cast<std::uint8_t>(t_sum[i] ^ (s_bytes[i] & rmask));
  }
  // 逐字节比较（无短路；输出公开 abort 决策）。
  std::uint8_t diff = 0;
  for (std::size_t i = 0; i < kIknpMsgBytes; ++i) {
    diff = static_cast<std::uint8_t>(diff | (lhs[i] ^ acc[i]));
  }
  secure_zero(acc, sizeof(acc));
  secure_zero(lhs, sizeof(lhs));
  if (diff != 0) {
    return Status::err({SclErrorCode::kVerificationFailed, "iknp: KOS check failed"});
  }
  return Status::ok();
}

// SCL_CT: transfer 掩码路径（coding-standard §4.1：OT 扩展掩码路径）。
// s 为秘密；q_i ⊕ b·s 掩码算术（b 公开索引）；无秘密相关分支。
// 审查要求：无秘密相关分支/索引/短路。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static Status iknp_sender_transfer(std::size_t m, const std::uint8_t* s16,
                                    const std::uint8_t* q_rows,
                                    const std::uint8_t* msgs0,
                                    const std::uint8_t* msgs1, std::uint8_t* y_frame) {
  for (std::size_t i = 0; i < m; ++i) {
    // v_b = q_i ⊕ b·s（b∈{0,1} 公开索引；两侧都算）。
    const std::uint8_t* q_i = q_rows + i * kIknpMsgBytes;
    std::uint8_t h[kIknpMsgBytes];
    for (unsigned b = 0; b < 2; ++b) {
      std::uint8_t v[kIknpMsgBytes];
      const std::uint8_t bmask = static_cast<std::uint8_t>(-(b & 1u));
      for (std::size_t k = 0; k < kIknpMsgBytes; ++k) {
        v[k] = static_cast<std::uint8_t>(q_i[k] ^ (s16[k] & bmask));
      }
      iknp_mask_hash(i, v, h);
      std::uint8_t* y_b = y_frame + i * 2 * kIknpMsgBytes + b * kIknpMsgBytes;
      const std::uint8_t* m_b = (b == 0 ? msgs0 : msgs1) + i * kIknpMsgBytes;
      for (std::size_t k = 0; k < kIknpMsgBytes; ++k) {
        y_b[k] = static_cast<std::uint8_t>(m_b[k] ^ h[k]);
      }
      secure_zero(v, sizeof(v));
    }
    secure_zero(h, sizeof(h));
  }
  return Status::ok();
}

Status IknpSender::transfer(const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                            std::uint8_t* y_frame) {
  if (!m_have_q) {
    return Status::err({SclErrorCode::kInvalidArgument, "iknp: base_ot_step2 first"});
  }
  return iknp_sender_transfer(m_num_ot, reinterpret_cast<const std::uint8_t*>(m_s.data()),
                              reinterpret_cast<const std::uint8_t*>(m_q.data()), msgs0,
                              msgs1, y_frame);
}

// ---- IknpReceiver ----

IknpReceiver::IknpReceiver() noexcept = default;

// SCL_CT: Base OT 列掩码路径（coding-standard §4.1：OT 扩展掩码路径——
// r 为秘密；payload 对的 1 侧 = T_{*,j} ⊕ r（列与 r 的 AND-XOR 掩码）。
// 审查要求：无秘密相关分支；r 仅进掩码算术（列 XOR r_i·…按行等价实现）。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static Status iknp_receiver_base_ot_step2(std::size_t mprime, std::size_t col_len,
                                           const sharea::SecretVec& t_rows,
                                           const sharea::SecretVec& r_bits,
                                           std::vector<NpSender>& np_base,
                                           const std::uint8_t* pk_frame,
                                           std::uint8_t* e_frame) {
  // 列打包（m'-bit，LSB-first）：col[i] = T[i][j]；掩码列 col_masked[i] =
  // col[i] ^ r_i（r 秘密——按位 XOR 无分支）。
  const auto* t_bytes = reinterpret_cast<const std::uint8_t*>(t_rows.data());
  const auto* r_bytes = reinterpret_cast<const std::uint8_t*>(r_bits.data());
  std::vector<std::uint8_t> col(col_len);
  std::vector<std::uint8_t> col_masked(col_len);
  for (std::size_t j = 0; j < kIknpKappa; ++j) {
    // 列 j（T 的 bit (i,j)——行 16B LSB-first：行 i 字节 j/8、位 j%8）。
    for (std::size_t k = 0; k < col_len; ++k) {
      col[k] = 0;
      col_masked[k] = 0;
    }
    for (std::size_t i = 0; i < mprime; ++i) {
      const std::uint8_t tbit =
          static_cast<std::uint8_t>((t_bytes[i * kIknpMsgBytes + (j >> 3)] >> (j & 7)) & 1u);
      const std::uint8_t rbit =
          static_cast<std::uint8_t>((r_bytes[i >> 3] >> (i & 7)) & 1u);
      // 掩码算术写入（无分支，§4.1）。
      const std::uint8_t cmask = static_cast<std::uint8_t>(1u << (i & 7));
      const std::uint8_t cmasked = static_cast<std::uint8_t>(tbit ^ rbit);
      col[i >> 3] = static_cast<std::uint8_t>(
          (col[i >> 3] & static_cast<std::uint8_t>(~cmask)) |
          (cmask & static_cast<std::uint8_t>(-(tbit & 1u))));
      col_masked[i >> 3] = static_cast<std::uint8_t>(
          (col_masked[i >> 3] & static_cast<std::uint8_t>(~cmask)) |
          (cmask & static_cast<std::uint8_t>(-(cmasked & 1u))));
    }
    // e_j = (E(T_{*,j}), E(T_{*,j} ⊕ r))（NP 加密；实例持 a_j）。
    std::uint8_t* e0 = e_frame + j * 2 * col_len;
    std::uint8_t* e1 = e0 + col_len;
    Status st = np_base[j].send_step2_encrypt(pk_frame + j * kNpDhFieldBytes, col.data(),
                                               col_masked.data(), col_len, e0, e1);
    if (st.is_err()) {
      secure_zero(col.data(), col.size());
      secure_zero(col_masked.data(), col_masked.size());
      return st;
    }
  }
  secure_zero(col.data(), col.size());
  secure_zero(col_masked.data(), col_masked.size());
  return Status::ok();
}

Status IknpReceiver::base_ot_step1(const std::uint8_t* choices, std::size_t num_ot,
                                   std::uint8_t* c_frame) {
  m_num_ot = num_ot;
  m_mprime = derive_mprime(num_ot);
  m_col_len = derive_col_len(m_mprime);
  // r（choice 向量 m'-bit）与 T（m' 行 × 16B）：Prg（独立 OS 种子流）。
  sharea::crypto::prg::Prg prg;
  const std::size_t r_words = (m_col_len + 7) / 8;
  m_r.resize(r_words);
  for (std::size_t i = 0; i < m_r.size(); ++i) {
    m_r[i] = 0;
  }
  prg.fill(m_r.data(), r_words);
  // 只保留低 m' 位（col_len 字节中尾部 pad 位清零——掩码正确性）。
  const auto* r_bytes_view = reinterpret_cast<const std::uint8_t*>(m_r.data());
  (void)r_bytes_view;
  {
    auto* rb = reinterpret_cast<std::uint8_t*>(m_r.data());
    const std::size_t used_bits = m_mprime;
    for (std::size_t i = used_bits; i < m_col_len * 8; ++i) {
      rb[i >> 3] = static_cast<std::uint8_t>(
          rb[i >> 3] & static_cast<std::uint8_t>(~(1u << (i & 7))));
    }
  }
  // choice bit 注入：r 的前 m 位 = choices（i ∈ [m]）；校验位域 [m, m')。
  {
    auto* rb = reinterpret_cast<std::uint8_t*>(m_r.data());
    for (std::size_t i = 0; i < m_num_ot; ++i) {
      const std::uint8_t cbit = static_cast<std::uint8_t>(choices[i] & 1u);
      const std::uint8_t cmask = static_cast<std::uint8_t>(1u << (i & 7));
      rb[i >> 3] = static_cast<std::uint8_t>(
          (rb[i >> 3] & static_cast<std::uint8_t>(~cmask)) |
          (cmask & static_cast<std::uint8_t>(-cbit)));
    }
  }
  // T 行随机化（m'×16B = m'×2 字）。
  m_t.assign(m_mprime * 2, 0);
  sharea::crypto::prg::Prg t_prg;  // 独立流（T 与 r 不同实例）
  t_prg.fill(m_t.data(), m_mprime * 2);
  // κ 个 NP payload 方实例（C 帧；实例存活到 step2）。
  m_np_base.clear();
  m_np_base.reserve(kIknpKappa);
  for (std::size_t j = 0; j < kIknpKappa; ++j) {
    m_np_base.emplace_back();
    Status st = m_np_base.back().send_step1_make_c(c_frame + j * kNpDhFieldBytes);
    if (st.is_err()) {
      return st;
    }
  }
  return Status::ok();
}

Status IknpReceiver::base_ot_step2(const std::uint8_t* pk_frame, std::uint8_t* e_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "iknp: base_ot_step1 first"});
  }
  return iknp_receiver_base_ot_step2(m_mprime, m_col_len, m_t, m_r, m_np_base,
                                      pk_frame, e_frame);
}

Status IknpReceiver::kos_check(const std::uint8_t* chi_frame, std::uint8_t* check_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "iknp: base_ot_step1 first"});
  }
  // t_sum = ⊕_{i:χ_i=1} t_i（κ-bit）；r_sum = ⊕_{i:χ_i=1} r_i（1 bit）。
  const auto* t_bytes = reinterpret_cast<const std::uint8_t*>(m_t.data());
  const auto* r_bytes = reinterpret_cast<const std::uint8_t*>(m_r.data());
  std::uint8_t t_sum[kIknpMsgBytes] = {0};
  std::uint8_t r_sum = 0;
  for (std::size_t i = 0; i < m_mprime; ++i) {
    // SCL_CT_PUB: χ 公开（帧传输值）。
    if (chi_frame[i] != 0) {
      xor16(t_sum, t_bytes + i * kIknpMsgBytes);
      r_sum = static_cast<std::uint8_t>(
          r_sum ^ ((r_bytes[i >> 3] >> (i & 7)) & 1u));
    }
  }
  std::memcpy(check_frame, t_sum, kIknpMsgBytes);
  check_frame[kIknpMsgBytes] = r_sum;
  // χ 存副本（open 无需 χ——校验帧已发；保持字段完整）。
  m_chi.assign(chi_frame, chi_frame + m_mprime);
  secure_zero(t_sum, sizeof(t_sum));
  return Status::ok();
}

// SCL_CT: open 掩码路径（coding-standard §4.1：OT 扩展掩码路径——
// r_i 为秘密；y_{r_i} 的选择经掩码算术（无 if(r_i)）。
// 审查要求：无秘密相关分支/索引/短路。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static void iknp_receiver_open(std::size_t m, const std::uint8_t* t_rows,
                               const std::uint8_t* r_bits, const std::uint8_t* y_frame,
                               std::uint8_t* out) {
  const auto* rb = r_bits;
  for (std::size_t i = 0; i < m; ++i) {
    const std::uint8_t ri = static_cast<std::uint8_t>((rb[i >> 3] >> (i & 7)) & 1u);
    const std::uint8_t rmask = static_cast<std::uint8_t>(-(ri & 1u));
    const std::uint8_t* y0 = y_frame + i * 2 * kIknpMsgBytes;
    const std::uint8_t* y1 = y0 + kIknpMsgBytes;
    std::uint8_t h[kIknpMsgBytes];
    iknp_mask_hash(i, t_rows + i * kIknpMsgBytes, h);
    for (std::size_t k = 0; k < kIknpMsgBytes; ++k) {
      // y_{r_i} 选择：掩码算术（无 if(ri)）。
      const std::uint8_t sel = y0[k] ^ ((y0[k] ^ y1[k]) & rmask);
      out[i * kIknpMsgBytes + k] = static_cast<std::uint8_t>(sel ^ h[k]);
    }
    secure_zero(h, sizeof(h));
  }
}

Status IknpReceiver::open(const std::uint8_t* y_frame, std::uint8_t* out) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "iknp: base_ot_step1 first"});
  }
  iknp_receiver_open(m_num_ot, reinterpret_cast<const std::uint8_t*>(m_t.data()),
                     reinterpret_cast<const std::uint8_t*>(m_r.data()), y_frame, out);
  return Status::ok();
}

// ---- 单进程联合入口 ----

Status iknp_joint_ot(const std::uint8_t* choices, std::size_t num_ot,
                     const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                     std::uint8_t* out_mb) {
  if (num_ot == 0) {
    return Status::ok();
  }
  // 派生帧长度（两侧同一公式）。
  const std::size_t mprime = derive_mprime(num_ot);
  const std::size_t col_len = derive_col_len(mprime);
  std::vector<std::uint8_t> c_frame(kIknpKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kIknpKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kIknpKappa * 2 * col_len);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kKosCheckFrameBytes);
  std::vector<std::uint8_t> y_frame(num_ot * 2 * kIknpMsgBytes);

  IknpReceiver receiver;
  IknpSender sender;
  Status st = Status::ok();
  // 帧 1：receiver 的 C。
  st = receiver.base_ot_step1(choices, num_ot, c_frame.data());
  if (st.is_err()) return st;
  // 帧 2：sender 的 PK（choice = s）。
  st = sender.base_ot_step1(c_frame.data(), num_ot, pk_frame.data());
  if (st.is_err()) return st;
  // 帧 3：receiver 的加密列对。
  st = receiver.base_ot_step2(pk_frame.data(), e_frame.data());
  if (st.is_err()) return st;
  // sender 解 Q。
  st = sender.base_ot_step2(e_frame.data());
  if (st.is_err()) return st;
  // KOS：sender 的 χ → receiver 的 check → sender 校验。
  st = sender.kos_make_chi(chi_frame.data());
  if (st.is_err()) return st;
  st = receiver.kos_check(chi_frame.data(), check_frame.data());
  if (st.is_err()) return st;
  st = sender.kos_verify(check_frame.data());
  if (st.is_err()) return st;
  // 帧 6：sender 的 y → receiver 解 m_{r_i}。
  st = sender.transfer(msgs0, msgs1, y_frame.data());
  if (st.is_err()) return st;
  st = receiver.open(y_frame.data(), out_mb);
  if (st.is_err()) return st;
  // 帧擦除（传输态缓冲含秘密派生物）。
  for (auto* buf : {&c_frame, &pk_frame, &e_frame, &chi_frame, &check_frame, &y_frame}) {
    secure_zero(buf->data(), buf->size());
  }
  return Status::ok();
}

}  // namespace sharea::crypto::ot
