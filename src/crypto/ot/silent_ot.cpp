// crypto/ot/silent_ot.cpp —— LS-IKNP Silent OT 实现（development-plan.md §6.3-1）
//
// 协议推导链见 silent_ot.h 头注（构造、通信量、局限三段）。实现要点：
// - **base 层 IKNP**：m''=κ 行的迷你 IKNP（NP payload = T_base 列 16B 恒定）；
// - **线性扩张**：T_full/r_full 在 receiver 侧 base_ot_step1 一次算全
//   （A 行公开）；Q 扩张在 sender 侧按需逐行（transfer/correlation/
//   kos_verify 内联，无状态冗余）；
// - **KOS**：w = χᵀ·A 两端独立算（公开值）；校验落 base 层（⊕_{k:w_k}）；
// - **模式 2 flip**：d_i = c_i ⊕ r_i（receiver）；y_b^i = m_{b⊕d_i} ⊕
//   H(i, q_i ⊕ b·s)（sender；b⊕d_i 公开索引）；
// - 扩展阶段（H/transfer/open）与 IKNP 平行独立实现（不调用 iknp.cpp——
//   两实现独立可对拍，跨编译单元零耦合）；
// - CT（§4.1 掩码路径）：payload 对构造、e 解选择、transfer、open、flip
//   全部 SCL_CT；秘密选择一律掩码算术（无 if(secret)）。
#include "crypto/ot/silent_ot.h"

#include <cstring>
#include <vector>

#include "crypto/prg/aes_ref.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::ot {

namespace {

// 单块 AES 后端（§7.2 运行时分发，一次决策——aarch64 → NEON CE；x86 → ref；
// iknp.cpp/dcf.cpp 同模式）。Silent OT 热路径（correlation pads / transfer /
// open 的 H 调用；债务 C 任务 2）：从 ref 查表切分发后端——帧序/协议语义
// 零改动，NEON 与 ref 逐块 bit 一致（prg_test 对拍断言覆盖）。
auto g_block_fn = sharea::crypto::prg::select_block_backend();

// A 矩阵公开密钥（公开协议参数——非秘密：A 是两端一致派生的公开结构，
// 其"随机外观"仅为行稠密性；coding-standard §4.3 的"随机源"指秘密随机性，
// A 属确定性公开派生，注记备查）。
constexpr std::uint8_t kSilentAKey[16] = {
    0x53, 0x49, 0x4c, 0x45, 0x4e, 0x54, 0x5f, 0x41,
    0x5f, 0x50, 0x55, 0x42, 0x4c, 0x49, 0x43, 0x01};

std::size_t silent_mprime(std::size_t num_ot) noexcept {
  return num_ot + kSilentCheckRows;
}

std::size_t silent_rbytes(std::size_t mprime) noexcept {
  return (mprime + 7) / 8;
}

// H(i, v16)：AES_{v16}(blk(i))（与 IKNP 同结构；域分离 0x53 区分协议族；
// 经分发后端执行）。
void silent_mask_hash(std::uint64_t i, const std::uint8_t* v16,
                      std::uint8_t* out16) noexcept {
  namespace prg_ns = sharea::crypto::prg;
  std::uint8_t blk[prg_ns::kAesBlockSize] = {0};
  blk[0] = 0x53;  // 域分离（Silent OT/LS-IKNP）
  for (int b = 0; b < 8; ++b) {
    blk[1 + b] = static_cast<std::uint8_t>(i >> (8 * b));  // LE64
  }
  prg_ns::Aes128RoundKeys rk = prg_ns::Aes128RoundKeys::expand(v16);
  g_block_fn(rk, blk, out16);
  secure_zero(blk, sizeof(blk));
}

inline void xor16(std::uint8_t* dst, const std::uint8_t* src) noexcept {
  for (std::size_t i = 0; i < 16; ++i) {
    dst[i] = static_cast<std::uint8_t>(dst[i] ^ src[i]);
  }
}

// 位工具（LSB-first；本地定义——与 iknp 实现保持独立，见文件头注）。
inline std::uint8_t sot_get_bit(const std::uint8_t* v, std::size_t i) noexcept {
  return static_cast<std::uint8_t>((v[i >> 3] >> (i & 7)) & 1u);
}

// q_i = ⊕_{k:A_{i,k}=1} q_base_k（A-行加权行和；q_base 行存 16B/行）。
// q_base 行值是秘密——纯 XOR 累加无分支（CT 由调用方函数整体标注覆盖）。
void silent_expand_row(std::uint64_t i, const std::uint8_t* qbase_rows, std::uint8_t* q16) noexcept {
  std::uint8_t a_row[kSilentSeedBytes];
  silent_a_row(i, a_row);
  for (std::size_t k = 0; k < 16; ++k) {
    q16[k] = 0;
  }
  for (std::size_t k = 0; k < kSilentKappa; ++k) {
    // SCL_CT_PUB: A_{i,k} 是公开值（公开矩阵派生）——分支于公开值不违规。
    if ((a_row[k >> 3] >> (k & 7)) & 1u) {
      xor16(q16, qbase_rows + k * kSilentMsgBytes);
    }
  }
  secure_zero(a_row, sizeof(a_row));
}

}  // namespace

// A_{i,k} = bit k of AES_{K_A}(0x53 || LE64(i) || 0×7)（公开；头注推导）。
void silent_a_row(std::uint64_t i, std::uint8_t* a_row16) noexcept {
  namespace prg_ns = sharea::crypto::prg;
  std::uint8_t blk[prg_ns::kAesBlockSize] = {0};
  blk[0] = 0x53;
  for (int b = 0; b < 8; ++b) {
    blk[1 + b] = static_cast<std::uint8_t>(i >> (8 * b));  // LE64
  }
  prg_ns::Aes128RoundKeys rk = prg_ns::Aes128RoundKeys::expand(kSilentAKey);
  g_block_fn(rk, blk, a_row16);
  secure_zero(blk, sizeof(blk));
}

// ---- SilentOtSender ----

SilentOtSender::SilentOtSender() noexcept = default;

Status SilentOtSender::base_ot_step1(const std::uint8_t* c_frame, std::size_t num_ot,
                                     std::uint8_t* pk_frame) {
  if (num_ot == 0 || num_ot > kSilentMaxOt) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: bad num_ot"});
  }
  m_num_ot = num_ot;
  m_mprime = silent_mprime(num_ot);
  // s ←$ {0,1}^κ（Prg）。
  sharea::crypto::prg::Prg prg;
  m_s.resize(kSilentKappa / 8);
  prg.fill(m_s.data(), 2);
  const auto* s_bytes = reinterpret_cast<const std::uint8_t*>(m_s.data());
  m_np_base.clear();
  m_np_base.reserve(kSilentKappa);
  for (std::size_t j = 0; j < kSilentKappa; ++j) {
    m_np_base.emplace_back(sot_get_bit(s_bytes, j));
    Status st = m_np_base.back().recv_step1_make_pk(c_frame + j * kNpDhFieldBytes,
                                                   pk_frame + j * kNpDhFieldBytes);
    if (st.is_err()) {
      return st;
    }
  }
  return Status::ok();
}

// SCL_CT: Base OT 掩码路径（coding-standard §4.1：OT 扩展掩码路径——
// 本方 s 为秘密；e 选择经掩码算术 sel = e0 ^ ((e0^e1)&(-s_j))，无 if(s_j)）。
// 审查要求：无秘密相关分支/索引；s_j 仅进掩码算术。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static Status silent_sender_base_ot_step2(const std::uint8_t* s16,
                                          std::vector<NpReceiver>& np_base,
                                          const std::uint8_t* e_frame,
                                          sharea::SecretVec& qbase_rows) {
  // 每对 payload 16B（恒定——离线通信核心）；解出 V_j = T_base_{*,j} ⊕
  // (s_j·r_base)（NP 解密剥 KDF）→ 散写 Q_base（κ 行，行存 16B）。
  qbase_rows.assign(kSilentKappa * 2, 0);
  std::uint8_t sel[kSilentSeedBytes];
  for (std::size_t j = 0; j < kSilentKappa; ++j) {
    const std::uint8_t* e0 = e_frame + j * 2 * kSilentSeedBytes;
    const std::uint8_t* e1 = e0 + kSilentSeedBytes;
    // s_j 秘密——e 选择的掩码算术（无 if(s_j)，§4.1）。
    const std::uint8_t sj = sot_get_bit(s16, j);
    const std::uint8_t smask = static_cast<std::uint8_t>(-(sj & 1u));
    for (std::size_t k = 0; k < kSilentSeedBytes; ++k) {
      sel[k] = static_cast<std::uint8_t>(e0[k] ^ ((e0[k] ^ e1[k]) & smask));
    }
    // NP 解密（实例持 NP 秘密 r_j）：out = V_j（κ-bit 列，LSB-first 16B）。
    Status st = np_base[j].recv_step2_open(sel, sel, kSilentSeedBytes, sel);
    if (st.is_err()) {
      secure_zero(sel, sizeof(sel));
      return st;
    }
    // 列散写到 Q_base 行存储：bit i of 列 j → Q_base 行 i 的 bit j
    // （i < κ——列长恰 128 bit = κ 行，无 pad 位）。
    auto* q_bytes = reinterpret_cast<std::uint8_t*>(qbase_rows.data());
    for (std::size_t i = 0; i < kSilentKappa; ++i) {
      const std::uint8_t bit =
          static_cast<std::uint8_t>((sel[i >> 3] >> (i & 7)) & 1u);
      // 掩码算术写入（行 i 的字节 j/8、位 j%8——i/j 公开坐标，bit 值秘密）。
      const std::uint8_t cmask = static_cast<std::uint8_t>(1u << (j & 7));
      const std::size_t byte_i = i * kSilentMsgBytes + (j >> 3);
      q_bytes[byte_i] = static_cast<std::uint8_t>(
          (q_bytes[byte_i] & static_cast<std::uint8_t>(~cmask)) |
          (cmask & static_cast<std::uint8_t>(-(bit & 1u))));
    }
    secure_zero(sel, sizeof(sel));
  }
  return Status::ok();
}

Status SilentOtSender::base_ot_step2(const std::uint8_t* e_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step1 first"});
  }
  Status st = silent_sender_base_ot_step2(
      reinterpret_cast<const std::uint8_t*>(m_s.data()), m_np_base, e_frame, m_qbase);
  if (st.is_err()) {
    return st;
  }
  m_have_q = true;
  return Status::ok();
}

Status SilentOtSender::kos_make_chi(std::uint8_t* chi_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step1 first"});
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

Status SilentOtSender::kos_verify(const std::uint8_t* check_frame) {
  if (!m_have_q) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step2 first"});
  }
  // w = χᵀ·A（公开值——χ 帧 + 公开矩阵派生）。
  std::vector<std::uint8_t> a_row(kSilentSeedBytes);
  std::uint8_t w[kSilentSeedBytes] = {0};
  for (std::size_t i = 0; i < m_mprime; ++i) {
    // SCL_CT_PUB: χ 公开（帧传输值）。
    if (m_chi[i] != 0) {
      silent_a_row(i, a_row.data());
      for (std::size_t k = 0; k < kSilentSeedBytes; ++k) {
        w[k] = static_cast<std::uint8_t>(w[k] ^ a_row[k]);
      }
    }
  }
  // 校验：⊕_{k:w_k=1} q_base_k ==? t_sum ⊕ (r_sum·s)（头注推导）。
  const std::uint8_t* t_sum = check_frame;
  const std::uint8_t r_sum = static_cast<std::uint8_t>(check_frame[kSilentMsgBytes] & 1u);
  const auto* qbase_bytes = reinterpret_cast<const std::uint8_t*>(m_qbase.data());
  std::uint8_t acc[kSilentMsgBytes] = {0};
  for (std::size_t k = 0; k < kSilentKappa; ++k) {
    // SCL_CT_PUB: w 公开（χ、A 派生）。
    if ((w[k >> 3] >> (k & 7)) & 1u) {
      xor16(acc, qbase_bytes + k * kSilentMsgBytes);
    }
  }
  const std::uint8_t rmask = static_cast<std::uint8_t>(-(r_sum & 1u));
  std::uint8_t lhs[kSilentMsgBytes];
  const auto* s_bytes = reinterpret_cast<const std::uint8_t*>(m_s.data());
  for (std::size_t i = 0; i < kSilentMsgBytes; ++i) {
    lhs[i] = static_cast<std::uint8_t>(t_sum[i] ^ (s_bytes[i] & rmask));
  }
  // 逐字节比较（无短路；输出公开 abort 决策，§4.8 无值差）。
  std::uint8_t diff = 0;
  for (std::size_t i = 0; i < kSilentMsgBytes; ++i) {
    diff = static_cast<std::uint8_t>(diff | (lhs[i] ^ acc[i]));
  }
  secure_zero(acc, sizeof(acc));
  secure_zero(lhs, sizeof(lhs));
  secure_zero(w, sizeof(w));
  if (diff != 0) {
    return Status::err({SclErrorCode::kVerificationFailed, "silent_ot: KOS check failed"});
  }
  return Status::ok();
}

// SCL_CT: 关联/传输掩码路径（coding-standard §4.1：OT 扩展掩码路径）。
// s 为秘密；q_i ⊕ b·s 掩码算术（b 公开索引）；无秘密相关分支。
// 审查要求：无秘密相关分支/索引/短路。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static void silent_sender_pads(std::size_t m, const std::uint8_t* s16,
                               const std::uint8_t* qbase_rows, std::uint8_t* x_frame) {
  std::uint8_t q_i[kSilentMsgBytes];
  for (std::size_t i = 0; i < m; ++i) {
    silent_expand_row(i, qbase_rows, q_i);
    std::uint8_t h[kSilentMsgBytes];
    for (unsigned b = 0; b < 2; ++b) {
      std::uint8_t v[kSilentMsgBytes];
      const std::uint8_t bmask = static_cast<std::uint8_t>(-(b & 1u));
      for (std::size_t k = 0; k < kSilentMsgBytes; ++k) {
        v[k] = static_cast<std::uint8_t>(q_i[k] ^ (s16[k] & bmask));
      }
      silent_mask_hash(i, v, h);
      std::uint8_t* x_b = x_frame + i * 2 * kSilentMsgBytes + b * kSilentMsgBytes;
      for (std::size_t k = 0; k < kSilentMsgBytes; ++k) {
        x_b[k] = h[k];
      }
      secure_zero(v, sizeof(v));
    }
    secure_zero(h, sizeof(h));
    secure_zero(q_i, sizeof(q_i));
  }
}

Status SilentOtSender::correlation_pads(std::uint8_t* x_frame) {
  if (!m_have_q) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step2 first"});
  }
  silent_sender_pads(m_num_ot, reinterpret_cast<const std::uint8_t*>(m_s.data()),
                     reinterpret_cast<const std::uint8_t*>(m_qbase.data()), x_frame);
  return Status::ok();
}

// SCL_CT: transfer 掩码路径（coding-standard §4.1：OT 扩展掩码路径——
// s 为秘密；q_i ⊕ b·s 掩码算术；b⊕d_i 公开索引（d 帧公开值））。
// 审查要求：无秘密相关分支/索引/短路。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static void silent_sender_transfer(std::size_t m, const std::uint8_t* s16,
                                   const std::uint8_t* qbase_rows,
                                   const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                                   const std::uint8_t* d_frame, std::uint8_t* y_frame) {
  std::uint8_t q_i[kSilentMsgBytes];
  for (std::size_t i = 0; i < m; ++i) {
    silent_expand_row(i, qbase_rows, q_i);
    std::uint8_t h[kSilentMsgBytes];
    for (unsigned b = 0; b < 2; ++b) {
      std::uint8_t v[kSilentMsgBytes];
      const std::uint8_t bmask = static_cast<std::uint8_t>(-(b & 1u));
      for (std::size_t k = 0; k < kSilentMsgBytes; ++k) {
        v[k] = static_cast<std::uint8_t>(q_i[k] ^ (s16[k] & bmask));
      }
      silent_mask_hash(i, v, h);
      // SCL_CT_PUB: d_i 公开（帧传输值）——b⊕d_i 公开索引。
      const unsigned idx = b ^ (d_frame[i] & 1u);
      const std::uint8_t* m_idx = (idx == 0 ? msgs0 : msgs1) + i * kSilentMsgBytes;
      std::uint8_t* y_b = y_frame + i * 2 * kSilentMsgBytes + b * kSilentMsgBytes;
      for (std::size_t k = 0; k < kSilentMsgBytes; ++k) {
        y_b[k] = static_cast<std::uint8_t>(m_idx[k] ^ h[k]);
      }
      secure_zero(v, sizeof(v));
    }
    secure_zero(h, sizeof(h));
    secure_zero(q_i, sizeof(q_i));
  }
}

Status SilentOtSender::transfer(const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                                const std::uint8_t* d_frame, std::uint8_t* y_frame) {
  if (!m_have_q) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step2 first"});
  }
  silent_sender_transfer(m_num_ot, reinterpret_cast<const std::uint8_t*>(m_s.data()),
                         reinterpret_cast<const std::uint8_t*>(m_qbase.data()), msgs0,
                         msgs1, d_frame, y_frame);
  return Status::ok();
}

// ---- SilentOtReceiver ----

SilentOtReceiver::SilentOtReceiver() noexcept = default;

Status SilentOtReceiver::base_ot_step1(std::size_t num_ot, std::uint8_t* c_frame) {
  if (num_ot == 0 || num_ot > kSilentMaxOt) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: bad num_ot"});
  }
  m_num_ot = num_ot;
  m_mprime = silent_mprime(num_ot);
  const std::size_t rbytes = silent_rbytes(m_mprime);
  // σ ←$ {0,1}^128；r_base ←$ {0,1}^κ（Prg，独立流）。
  sharea::crypto::prg::Prg prg;
  m_seed.resize(kSilentSeedBytes / 8);
  prg.fill(m_seed.data(), 2);
  m_rbase.resize(kSilentSeedBytes / 8);
  prg.fill(m_rbase.data(), 2);
  // T_base（κ 行 × 16B）：行 k = AES_σ(0x53||LE64(k))。
  m_tbase.assign(kSilentKappa * 2, 0);
  auto* tb_bytes = reinterpret_cast<std::uint8_t*>(m_tbase.data());
  {
    namespace prg_ns = sharea::crypto::prg;
    const auto* seed_b = reinterpret_cast<const std::uint8_t*>(m_seed.data());
    for (std::size_t k = 0; k < kSilentKappa; ++k) {
      std::uint8_t blk[prg_ns::kAesBlockSize] = {0};
      blk[0] = 0x53;
      for (int b = 0; b < 8; ++b) {
        blk[1 + b] = static_cast<std::uint8_t>(k >> (8 * b));  // LE64
      }
      prg_ns::Aes128RoundKeys rk = prg_ns::Aes128RoundKeys::expand(seed_b);
      g_block_fn(rk, blk, tb_bytes + k * kSilentMsgBytes);
      secure_zero(blk, sizeof(blk));
    }
  }
  // 全量扩张（receiver 本地，零通信）：t_i = ⊕_{k:A_{i,k}} t_base_k；
  // r_i = ⊕_{k:A_{i,k}} r_base_k（m_t：m' 行；m_r：ceil(m'/8) 字节）。
  m_t.assign(m_mprime * 2, 0);
  auto* t_bytes = reinterpret_cast<std::uint8_t*>(m_t.data());
  const auto* rb_bytes = reinterpret_cast<const std::uint8_t*>(m_rbase.data());
  m_r.assign((rbytes + 7) / 8, 0);
  auto* r_bytes = reinterpret_cast<std::uint8_t*>(m_r.data());
  for (std::size_t w = 0; w < m_r.size() * 8; ++w) {
    r_bytes[w >> 3] = static_cast<std::uint8_t>(
        r_bytes[w >> 3] & static_cast<std::uint8_t>(~(1u << (w & 7))));
  }
  {
    std::vector<std::uint8_t> a_row(kSilentSeedBytes);
    for (std::size_t i = 0; i < m_mprime; ++i) {
      silent_a_row(i, a_row.data());
      std::uint8_t t_acc[kSilentMsgBytes] = {0};
      std::uint8_t rbit = 0;
      for (std::size_t k = 0; k < kSilentKappa; ++k) {
        // SCL_CT_PUB: A_{i,k} 公开（公开矩阵派生）。
        if ((a_row[k >> 3] >> (k & 7)) & 1u) {
          xor16(t_acc, tb_bytes + k * kSilentMsgBytes);
          rbit = static_cast<std::uint8_t>(
              rbit ^ ((rb_bytes[k >> 3] >> (k & 7)) & 1u));
        }
      }
      std::memcpy(t_bytes + i * kSilentMsgBytes, t_acc, kSilentMsgBytes);
      // rbit 写入 r（掩码算术——rbit 秘密值，坐标 i 公开）。
      const std::uint8_t cmask = static_cast<std::uint8_t>(1u << (i & 7));
      r_bytes[i >> 3] = static_cast<std::uint8_t>(
          (r_bytes[i >> 3] & static_cast<std::uint8_t>(~cmask)) |
          (cmask & static_cast<std::uint8_t>(-(rbit & 1u))));
      secure_zero(t_acc, sizeof(t_acc));
    }
  }
  // κ 个 NP payload 方实例（C 帧；实例存活到 step2）。
  m_np_base.clear();
  m_np_base.reserve(kSilentKappa);
  for (std::size_t j = 0; j < kSilentKappa; ++j) {
    m_np_base.emplace_back();
    Status st = m_np_base.back().send_step1_make_c(c_frame + j * kNpDhFieldBytes);
    if (st.is_err()) {
      return st;
    }
  }
  return Status::ok();
}

// SCL_CT: Base OT 列掩码路径（coding-standard §4.1：OT 扩展掩码路径——
// r_base 为秘密；payload 对的 1 侧 = T_base_{*,j} ⊕ r_base（列 XOR 掩码，
// 无分支）。payload 16B 恒定（离线通信核心——与 m 无关）。
// 审查要求：无秘密相关分支；r_base 仅进掩码算术。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static Status silent_receiver_base_ot_step2(const sharea::SecretVec& tbase_rows,
                                            const sharea::SecretVec& rbase_bits,
                                            std::vector<NpSender>& np_base,
                                            const std::uint8_t* pk_frame,
                                            std::uint8_t* e_frame) {
  // 列 j（κ=128 bit，LSB-first 打包 16B）：col[i] = T_base[i][j]；
  // 掩码列 col_masked = col ⊕ r_base（κ-bit，无分支 XOR）。
  const auto* t_bytes = reinterpret_cast<const std::uint8_t*>(tbase_rows.data());
  const auto* r_bytes = reinterpret_cast<const std::uint8_t*>(rbase_bits.data());
  std::uint8_t col[kSilentSeedBytes];
  std::uint8_t col_masked[kSilentSeedBytes];
  for (std::size_t j = 0; j < kSilentKappa; ++j) {
    for (std::size_t k = 0; k < kSilentSeedBytes; ++k) {
      col[k] = 0;
      col_masked[k] = 0;
    }
    for (std::size_t i = 0; i < kSilentKappa; ++i) {
      // 坐标推导：col 打包的 bit i（行 i）在字节 i>>3 位 i&7；
      // tbit = T_base 行 i 的 bit j（行存储 16B：字节 i*16 + (j>>3) 位 j&7）。
      const std::uint8_t tbit = static_cast<std::uint8_t>(
          (t_bytes[i * kSilentMsgBytes + (j >> 3)] >> (j & 7)) & 1u);
      // r_base_i 秘密——掩码算术（无 if(r_base_i)，§4.1）。
      const std::uint8_t rbit =
          static_cast<std::uint8_t>((r_bytes[i >> 3] >> (i & 7)) & 1u);
      const std::uint8_t cbit = static_cast<std::uint8_t>(tbit ^ rbit);
      // 掩码算术写入（无分支，§4.1）。
      const std::uint8_t cmask = static_cast<std::uint8_t>(1u << (i & 7));
      col[i >> 3] = static_cast<std::uint8_t>(
          (col[i >> 3] & static_cast<std::uint8_t>(~cmask)) |
          (cmask & static_cast<std::uint8_t>(-(tbit & 1u))));
      col_masked[i >> 3] = static_cast<std::uint8_t>(
          (col_masked[i >> 3] & static_cast<std::uint8_t>(~cmask)) |
          (cmask & static_cast<std::uint8_t>(-(cbit & 1u))));
    }
    std::uint8_t* e0 = e_frame + j * 2 * kSilentSeedBytes;
    std::uint8_t* e1 = e0 + kSilentSeedBytes;
    Status st = np_base[j].send_step2_encrypt(pk_frame + j * kNpDhFieldBytes, col,
                                              col_masked, kSilentSeedBytes, e0, e1);
    if (st.is_err()) {
      secure_zero(col, sizeof(col));
      secure_zero(col_masked, sizeof(col_masked));
      return st;
    }
    secure_zero(col, sizeof(col));
    secure_zero(col_masked, sizeof(col_masked));
  }
  return Status::ok();
}

Status SilentOtReceiver::base_ot_step2(const std::uint8_t* pk_frame, std::uint8_t* e_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step1 first"});
  }
  return silent_receiver_base_ot_step2(m_tbase, m_rbase, m_np_base, pk_frame, e_frame);
}

Status SilentOtReceiver::kos_check(const std::uint8_t* chi_frame, std::uint8_t* check_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step1 first"});
  }
  // w = χᵀ·A（公开）；t_sum = ⊕_{k:w_k} t_base_k；r_sum = ⊕_{k:w_k} r_base_k。
  std::vector<std::uint8_t> a_row(kSilentSeedBytes);
  std::uint8_t w[kSilentSeedBytes] = {0};
  for (std::size_t i = 0; i < m_mprime; ++i) {
    // SCL_CT_PUB: χ 公开（帧传输值）。
    if (chi_frame[i] != 0) {
      silent_a_row(i, a_row.data());
      for (std::size_t k = 0; k < kSilentSeedBytes; ++k) {
        w[k] = static_cast<std::uint8_t>(w[k] ^ a_row[k]);
      }
    }
  }
  const auto* tb_bytes = reinterpret_cast<const std::uint8_t*>(m_tbase.data());
  const auto* rb_bytes = reinterpret_cast<const std::uint8_t*>(m_rbase.data());
  std::uint8_t t_sum[kSilentMsgBytes] = {0};
  std::uint8_t r_sum = 0;
  for (std::size_t k = 0; k < kSilentKappa; ++k) {
    // SCL_CT_PUB: w 公开（χ、A 派生）。
    if ((w[k >> 3] >> (k & 7)) & 1u) {
      xor16(t_sum, tb_bytes + k * kSilentMsgBytes);
      r_sum = static_cast<std::uint8_t>(
          r_sum ^ ((rb_bytes[k >> 3] >> (k & 7)) & 1u));
    }
  }
  std::memcpy(check_frame, t_sum, kSilentMsgBytes);
  check_frame[kSilentMsgBytes] = r_sum;
  m_chi.assign(chi_frame, chi_frame + m_mprime);
  secure_zero(t_sum, sizeof(t_sum));
  secure_zero(w, sizeof(w));
  return Status::ok();
}

// SCL_CT: flip 导出掩码路径（coding-standard §4.1——r_i 为秘密；
// d_i = c_i ⊕ r_i 逐位 XOR 无分支（r_i 移位提取，无 if(r_i)））。
// 审查要求：无秘密相关分支/索引/短路。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static void silent_receiver_make_flip(std::size_t m, const std::uint8_t* r_bits,
                                      const std::uint8_t* choices, std::uint8_t* d_frame) {
  for (std::size_t i = 0; i < m; ++i) {
    const std::uint8_t rbit = static_cast<std::uint8_t>((r_bits[i >> 3] >> (i & 7)) & 1u);
    d_frame[i] = static_cast<std::uint8_t>(choices[i] ^ rbit);
  }
}

Status SilentOtReceiver::online_make_flip(const std::uint8_t* choices, std::uint8_t* d_frame) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step1 first"});
  }
  silent_receiver_make_flip(m_num_ot, reinterpret_cast<const std::uint8_t*>(m_r.data()),
                            choices, d_frame);
  return Status::ok();
}

Status SilentOtReceiver::correlation_out(std::uint8_t* r_out, std::uint8_t* pads_out) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step1 first"});
  }
  // (r_i, H(i, t_i))——receiver 侧关联（r_i 字节语义 0/1）。
  const auto* t_bytes = reinterpret_cast<const std::uint8_t*>(m_t.data());
  for (std::size_t i = 0; i < m_num_ot; ++i) {
    const std::uint8_t rbit = static_cast<std::uint8_t>((reinterpret_cast<const std::uint8_t*>(
                                     m_r.data())[i >> 3] >> (i & 7)) & 1u);
    r_out[i] = rbit;
    silent_mask_hash(i, t_bytes + i * kSilentMsgBytes, pads_out + i * kSilentMsgBytes);
  }
  return Status::ok();
}

// SCL_CT: open 掩码路径（coding-standard §4.1——r_i 为秘密；
// y_{r_i} 选择经掩码算术（无 if(r_i)）。
// 审查要求：无秘密相关分支/索引/短路。
// [[clang::annotate("scl-constant-time")]]
SCL_CT_ANNOTATE
static void silent_receiver_open(std::size_t m, const std::uint8_t* t_rows,
                                 const std::uint8_t* r_bits, const std::uint8_t* y_frame,
                                 std::uint8_t* out) {
  for (std::size_t i = 0; i < m; ++i) {
    const std::uint8_t ri = static_cast<std::uint8_t>((r_bits[i >> 3] >> (i & 7)) & 1u);
    const std::uint8_t rmask = static_cast<std::uint8_t>(-(ri & 1u));
    const std::uint8_t* y0 = y_frame + i * 2 * kSilentMsgBytes;
    const std::uint8_t* y1 = y0 + kSilentMsgBytes;
    std::uint8_t h[kSilentMsgBytes];
    silent_mask_hash(i, t_rows + i * kSilentMsgBytes, h);
    for (std::size_t k = 0; k < kSilentMsgBytes; ++k) {
      // y_{r_i} 选择：掩码算术（无 if(ri)）。
      const std::uint8_t sel = static_cast<std::uint8_t>(y0[k] ^ ((y0[k] ^ y1[k]) & rmask));
      out[i * kSilentMsgBytes + k] = static_cast<std::uint8_t>(sel ^ h[k]);
    }
    secure_zero(h, sizeof(h));
  }
}

Status SilentOtReceiver::open(const std::uint8_t* y_frame, std::uint8_t* out) {
  if (m_num_ot == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "silent_ot: base_ot_step1 first"});
  }
  silent_receiver_open(m_num_ot, reinterpret_cast<const std::uint8_t*>(m_t.data()),
                       reinterpret_cast<const std::uint8_t*>(m_r.data()), y_frame, out);
  return Status::ok();
}

// ---- 单进程联合入口 ----

Status silent_ot_joint_ot(const std::uint8_t* choices, std::size_t num_ot,
                          const std::uint8_t* msgs0, const std::uint8_t* msgs1,
                          std::uint8_t* out_mb) {
  if (num_ot == 0) {
    return Status::ok();
  }
  const std::size_t mprime = silent_mprime(num_ot);
  std::vector<std::uint8_t> c_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kSilentEFrameBytes);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kSilentCheckFrameBytes);
  std::vector<std::uint8_t> d_frame(num_ot);
  std::vector<std::uint8_t> y_frame(num_ot * 2 * kSilentMsgBytes);

  SilentOtReceiver receiver;
  SilentOtSender sender;
  Status st = Status::ok();
  // 离线：Base OT 三帧 + KOS 三帧。
  st = receiver.base_ot_step1(num_ot, c_frame.data());
  if (st.is_err()) return st;
  st = sender.base_ot_step1(c_frame.data(), num_ot, pk_frame.data());
  if (st.is_err()) return st;
  st = receiver.base_ot_step2(pk_frame.data(), e_frame.data());
  if (st.is_err()) return st;
  st = sender.base_ot_step2(e_frame.data());
  if (st.is_err()) return st;
  st = sender.kos_make_chi(chi_frame.data());
  if (st.is_err()) return st;
  st = receiver.kos_check(chi_frame.data(), check_frame.data());
  if (st.is_err()) return st;
  st = sender.kos_verify(check_frame.data());
  if (st.is_err()) return st;
  // 在线：flip 帧 + y 帧（chosen 模式）。
  st = receiver.online_make_flip(choices, d_frame.data());
  if (st.is_err()) return st;
  st = sender.transfer(msgs0, msgs1, d_frame.data(), y_frame.data());
  if (st.is_err()) return st;
  st = receiver.open(y_frame.data(), out_mb);
  if (st.is_err()) return st;
  for (auto* buf : {&c_frame, &pk_frame, &e_frame, &chi_frame, &check_frame, &d_frame,
                    &y_frame}) {
    secure_zero(buf->data(), buf->size());
  }
  return Status::ok();
}

Status silent_ot_joint_correlate(std::size_t num_ot, std::uint8_t* x_frame,
                                 std::uint8_t* r_out, std::uint8_t* pads_out) {
  if (num_ot == 0) {
    return Status::ok();
  }
  const std::size_t mprime = silent_mprime(num_ot);
  std::vector<std::uint8_t> c_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(kSilentKappa * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(kSilentEFrameBytes);
  std::vector<std::uint8_t> chi_frame(mprime);
  std::vector<std::uint8_t> check_frame(kSilentCheckFrameBytes);

  SilentOtReceiver receiver;
  SilentOtSender sender;
  Status st = Status::ok();
  st = receiver.base_ot_step1(num_ot, c_frame.data());
  if (st.is_err()) return st;
  st = sender.base_ot_step1(c_frame.data(), num_ot, pk_frame.data());
  if (st.is_err()) return st;
  st = receiver.base_ot_step2(pk_frame.data(), e_frame.data());
  if (st.is_err()) return st;
  st = sender.base_ot_step2(e_frame.data());
  if (st.is_err()) return st;
  st = sender.kos_make_chi(chi_frame.data());
  if (st.is_err()) return st;
  st = receiver.kos_check(chi_frame.data(), check_frame.data());
  if (st.is_err()) return st;
  st = sender.kos_verify(check_frame.data());
  if (st.is_err()) return st;
  // 在线零通信：两端本地派生关联。
  st = sender.correlation_pads(x_frame);
  if (st.is_err()) return st;
  st = receiver.correlation_out(r_out, pads_out);
  if (st.is_err()) return st;
  for (auto* buf : {&c_frame, &pk_frame, &e_frame, &chi_frame, &check_frame}) {
    secure_zero(buf->data(), buf->size());
  }
  return Status::ok();
}

}  // namespace sharea::crypto::ot
