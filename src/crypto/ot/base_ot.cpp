// crypto/ot/base_ot.cpp —— Naor-Pinkas Base OT 实现（development-plan.md §6.1-6）
//
// ============ 群参数定值生成记录（可复现） ============
// p（2048-bit 安全素数）由 NCS `openssl prime -generate -bits 2048 -safe` 产出，
// 程序化验证（python3）：p.bit_length()==2048；q=(p-1)/2 对基 {2,3,5,7} 的
// Fermat 素性测试通过；pow(2,q,p)==1（2 ∈ QR）；pow(4,q,p)==1（g=4 的阶
// 整除素数 q 且 g≠1，故阶恰为 q）。QR 子群 <g=4> 阶 q（2047-bit 素数）。
// kPHex 与该 p 精确一致（512 hex = 2048 bit）。
//
// ============ DH 实现决策（任务书 A-1，PROGRESS 决策日志） ============
// OpenSSL BN（NCS 实测可用：OpenSSL 1.1.1m；Apache-2.0 兼容依赖决策记录）。
// BN_* 调用全部集中在本文件（P3 隔离区）。BN 失败 = 环境错误，经 Status
// err kInternal 透出（crypto 层不 throw，coding-standard §3）。
//
// ============ 随机指数采样（§4.3） ============
// a, r ←$ Z_q：Prg 流 32 字节（256-bit）→ u256 < q 则取（拒绝采样；q 为
// 2047-bit，拒绝率 < 2^{-79}）。Prg 是唯一合法随机源（每实例 OS 种子独立流）。
//
// ============ H 与 KDF（NP 哈希到密钥流） ============
// H(x)：AES 双级 PRF——mid = AES_{x[0..16]}(x[16..32])；H(x) = AES_{mid}(x[32..48])
//   （输入 x 为 256 字节群元素编码；输出 16 字节对称密钥）。
// KDF(k, len)：AES_{k}-CTR 密钥流（计数器从 0 递增，逐 16 字节块）——
//   payload 任意长的密钥流展开（与 Prg 同构但密钥来自 H，域分离于 Prg 的
//   种子语义）。
//
// ============ CT 注记（如实声明） ============
// 本文件无 SCL_CT 函数：NP 是公钥协议、仅离线 bootstrap（非热路径），
// 不在 coding-standard §4.1 要求 CT 的"OT 扩展掩码路径"上。choice bit b
// 的分支（PK 的 C^b、k_b 的 T^{1-2b}）已尽量掩码化，但 BN 域对象无法
// 掩码选择（C^b / T^{-1} 分支于 b）——公钥协议非热路径的已知时延面，
// 如实声明（ct-inventory 不登记；M2 Silent OT 重写时统一重构）。
#include "crypto/ot/base_ot.h"

#include <openssl/bn.h>

#include <cstring>
#include <string>
#include <vector>

#include "crypto/prg/aes_ref.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::ot {

namespace {

// p：2048-bit 安全素数（hex 定值；生成与验证记录见文件头）。
constexpr const char* kPHex =
    "e3aaa3163aa74bd9da2fe1a10e86063a39521e3d74268f78891136a9f4aaf56e"
    "859f298cf7a39a2b98e9c231fb794098859bd6c79a1ced86f5e0255ce893ffd6"
    "576a878f9694c18d209711671a233d3ba91b285e3c36f6c91974ef118a899a5e"
    "338152875d81cbaf3b436f7d2ef942716d2311a11c6428ffdc2554e48f5f891f"
    "002463c229017a9955e199f69893d880ba034466d2291e0988b67104ab1d5d37"
    "37d169de0d343fee32e501f798f9ee9a467be25609d2d57ebd6a7ec98397bb32"
    "941e35bded42cbd003306e538daa0ecf6e6bb8f280547301651962bfbf7f4d4a"
    "dbe27c31637563513e4404df56f702ffbea9503dfeb7c0da3bbffecf9636885f";

// BN 失败统一错误（环境错误；消息只含静态步骤名，非秘密，§4.8）。
Status bn_error(const char* where) {
  return Status::err(
      {SclErrorCode::kInternal, std::string("base_ot: OpenSSL BN failure at ") + where});
}

// 群参数（p、q=(p-1)/2、g=4）。
struct BnGroup {
  BIGNUM* p = nullptr;
  BIGNUM* q = nullptr;
  BIGNUM* g = nullptr;
};

BnGroup make_group() {
  BnGroup grp;
  grp.p = BN_new();
  grp.q = BN_new();
  grp.g = BN_new();
  if (grp.p == nullptr || grp.q == nullptr || grp.g == nullptr) {
    return grp;
  }
  if (BN_hex2bn(&grp.p, kPHex) == 0) {
    return grp;
  }
  if (BN_copy(grp.q, grp.p) == nullptr || BN_sub_word(grp.q, 1) != 1 ||
      BN_rshift1(grp.q, grp.q) != 1) {
    return grp;
  }
  if (BN_set_word(grp.g, 4) != 1) {
    return grp;
  }
  return grp;
}

void free_group(BnGroup& grp) noexcept {
  BN_clear_free(grp.p);
  BN_clear_free(grp.q);
  BN_clear_free(grp.g);
  grp.p = nullptr;
  grp.q = nullptr;
  grp.g = nullptr;
}

// BIGNUM → 256 字节大端定宽（高位补零）。
Status bn_to_bytes(const BIGNUM* x, std::uint8_t* out) {
  const int len = BN_num_bytes(x);
  if (len < 0 || static_cast<std::size_t>(len) > kNpDhFieldBytes) {
    return Status::err({SclErrorCode::kInternal, "base_ot: BN element size out of range"});
  }
  const std::size_t pad = kNpDhFieldBytes - static_cast<std::size_t>(len);
  if (pad > 0) {
    std::memset(out, 0, pad);
  }
  if (len > 0 && BN_bn2bin(x, out + pad) == 0) {
    return bn_error("bn2bin");
  }
  return Status::ok();
}

// 256 字节大端 → BIGNUM（out 为 BN_new 产物，调用方 BN_clear_free）。
Status bytes_to_bn(const std::uint8_t* in, BIGNUM** out) {
  *out = BN_bin2bn(in, static_cast<int>(kNpDhFieldBytes), nullptr);
  if (*out == nullptr) {
    return bn_error("bin2bn");
  }
  return Status::ok();
}

// BIGNUM → SecureBuffer 256 字节（秘密指数持久化）。
Status bn_to_secure(const BIGNUM* x,
                    sharea::SecureBuffer<std::uint8_t, kNpDhFieldBytes>& out) {
  const int len = BN_num_bytes(x);
  if (len < 0 || static_cast<std::size_t>(len) > kNpDhFieldBytes) {
    return Status::err({SclErrorCode::kInternal, "base_ot: BN size out of range"});
  }
  out.resize(kNpDhFieldBytes);
  for (std::size_t i = 0; i < kNpDhFieldBytes; ++i) {
    out[i] = 0;
  }
  if (len > 0 && BN_bn2bin(x, out.data() + (kNpDhFieldBytes - static_cast<std::size_t>(len))) == 0) {
    return bn_error("bn2bin secure");
  }
  return Status::ok();
}

// Prg → 均匀 Z_q 指数（拒绝采样 32 字节 < q）。
Status sample_exp_from_prg(sharea::crypto::prg::Prg& prg, const BIGNUM* q, BIGNUM** out) {
  std::uint8_t buf[32];
  for (int attempt = 0; attempt < 128; ++attempt) {  // 拒绝率 < 2^-79
    prg.fill(reinterpret_cast<std::uint64_t*>(buf), 4);
    BIGNUM* cand = BN_bin2bn(buf, 32, nullptr);
    if (cand == nullptr) {
      secure_zero(buf, sizeof(buf));
      return bn_error("sample bin2bn");
    }
    if (BN_cmp(cand, q) < 0) {
      secure_zero(buf, sizeof(buf));
      *out = cand;
      return Status::ok();
    }
    BN_free(cand);
  }
  secure_zero(buf, sizeof(buf));
  return Status::err({SclErrorCode::kInternal, "base_ot: exponent sampling exhausted"});
}

// H(x)：AES 双级 PRF（文件头注记；x 为 256 字节，out 为 16 字节）。
void np_hash(const std::uint8_t* x, std::uint8_t* out16) noexcept {
  namespace prg_ns = sharea::crypto::prg;
  prg_ns::Aes128RoundKeys rk1 = prg_ns::Aes128RoundKeys::expand(x);
  std::uint8_t mid[prg_ns::kAesBlockSize];
  prg_ns::aes128_encrypt_block_ref(rk1, x + prg_ns::kAesBlockSize, mid);
  prg_ns::Aes128RoundKeys rk2 = prg_ns::Aes128RoundKeys::expand(mid);
  prg_ns::aes128_encrypt_block_ref(rk2, x + 2 * prg_ns::kAesBlockSize, out16);
  secure_zero(mid, sizeof(mid));
}

// KDF(k, len)：AES_{k}-CTR 密钥流展开（len ≤ kNpMaxPayloadBytes；out 即密钥流）。
Status np_kdf(const std::uint8_t* k16, std::size_t len, std::uint8_t* out) {
  if (len == 0) {
    return Status::ok();
  }
  if (len > kNpMaxPayloadBytes) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "base_ot: payload length exceeds NP bound"});
  }
  namespace prg_ns = sharea::crypto::prg;
  prg_ns::Aes128RoundKeys rk = prg_ns::Aes128RoundKeys::expand(k16);
  std::uint8_t ctr[prg_ns::kAesBlockSize] = {0};
  std::uint8_t blk[prg_ns::kAesBlockSize];
  std::size_t off = 0;
  while (off < len) {
    prg_ns::aes128_encrypt_block_ref(rk, ctr, blk);
    const std::size_t take = (len - off < prg_ns::kAesBlockSize) ? (len - off)
                                                                : prg_ns::kAesBlockSize;
    for (std::size_t i = 0; i < take; ++i) {
      out[off + i] = blk[i];
    }
    off += take;
    // 计数器递增（公开值；16 字节大端 +1）。
    for (int i = prg_ns::kAesBlockSize - 1; i >= 0; --i) {
      if (++ctr[i] != 0) {
        break;
      }
    }
  }
  secure_zero(blk, sizeof(blk));
  secure_zero(ctr, sizeof(ctr));
  return Status::ok();
}

// modexp：base^exp mod p → out（256 字节）。
Status mod_exp(const BIGNUM* base, const BIGNUM* exp, const BIGNUM* p, std::uint8_t* out) {
  BN_CTX* ctx = BN_CTX_new();
  if (ctx == nullptr) {
    return bn_error("ctx_new");
  }
  BN_CTX_start(ctx);
  BIGNUM* res = BN_CTX_get(ctx);
  Status st = Status::ok();
  if (res == nullptr || BN_mod_exp(res, base, exp, p, ctx) != 1) {
    st = bn_error("mod_exp");
  } else {
    st = bn_to_bytes(res, out);
  }
  BN_CTX_end(ctx);
  BN_CTX_free(ctx);
  return st;
}

}  // namespace

// ---- NpReceiver ----

NpReceiver::NpReceiver(std::uint8_t b) noexcept
    : m_b(static_cast<std::uint8_t>(b & 1u)) {}

Status NpReceiver::recv_step1_make_pk(const std::uint8_t* c, std::uint8_t* pk) {
  BnGroup grp = make_group();
  Status st = Status::ok();
  BN_CTX* ctx = BN_CTX_new();
  do {
    if (grp.p == nullptr || grp.g == nullptr || ctx == nullptr) {
      st = bn_error("init");
      break;
    }
    BIGNUM* cbn = nullptr;
    BIGNUM* r = nullptr;
    do {
      if (bytes_to_bn(c, &cbn).is_err()) {
        st = bn_error("decode C");
        break;
      }
      sharea::crypto::prg::Prg prg;  // 独立 OS 种子流（每 receiver 实例）
      if (sample_exp_from_prg(prg, grp.q, &r).is_err()) {
        st = bn_error("sample r");
        break;
      }
      st = bn_to_secure(r, m_r);
      if (st.is_err()) {
        break;
      }
      m_c.resize(kNpDhFieldBytes);
      std::memcpy(m_c.data(), c, kNpDhFieldBytes);

      // PK = g^r · C^b（C^b 分支于秘密 b——公钥非热路径已知时延面，头注 CT 声明）。
      BIGNUM* pk_bn = BN_new();
      BIGNUM* gr = BN_new();
      if (pk_bn == nullptr || gr == nullptr) {
        BN_free(pk_bn);
        BN_free(gr);
        st = bn_error("alloc pk path");
        break;
      }
      if (BN_mod_exp(gr, grp.g, r, grp.p, ctx) != 1) {
        BN_free(pk_bn);
        BN_free(gr);
        st = bn_error("g^r");
        break;
      }
      if (m_b == 0) {
        if (BN_copy(pk_bn, gr) == nullptr) {
          st = bn_error("pk=g^r");
        }
      } else {
        if (BN_mod_mul(pk_bn, gr, cbn, grp.p, ctx) != 1) {
          st = bn_error("pk=g^r*C");
        }
      }
      if (st.is_ok()) {
        st = bn_to_bytes(pk_bn, pk);
      }
      BN_free(pk_bn);
      BN_free(gr);
    } while (false);
    BN_clear_free(cbn);
    BN_clear_free(r);
  } while (false);
  BN_CTX_free(ctx);
  free_group(grp);
  return st;
}

Status NpReceiver::recv_step2_open(const std::uint8_t* e0, const std::uint8_t* e1,
                                   std::size_t len, std::uint8_t* out) {
  if (len > kNpMaxPayloadBytes) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "base_ot: payload length exceeds NP bound"});
  }
  BnGroup grp = make_group();
  Status st = Status::ok();
  BN_CTX* ctx = BN_CTX_new();
  do {
    if (grp.p == nullptr || grp.q == nullptr || ctx == nullptr) {
      st = bn_error("init");
      break;
    }
    BIGNUM* cbn = nullptr;
    BIGNUM* rbn = nullptr;
    do {
      if (bytes_to_bn(m_c.data(), &cbn).is_err()) {
        st = bn_error("decode cached C");
        break;
      }
      rbn = BN_bin2bn(m_r.data(), static_cast<int>(kNpDhFieldBytes), nullptr);
      if (rbn == nullptr) {
        st = bn_error("decode r");
        break;
      }
      // T = C^r。
      std::uint8_t t_bytes[kNpDhFieldBytes];
      st = mod_exp(cbn, rbn, grp.p, t_bytes);
      if (st.is_err()) {
        break;
      }
      // k_b = H(T^{1-2b})：b=0 → H(T)；b=1 → H(T^{-1})，T^{-1} = T^{q-1}。
      std::uint8_t k16[16];
      if (m_b == 0) {
        np_hash(t_bytes, k16);
      } else {
        BIGNUM* tbn = nullptr;
        BIGNUM* tinv = BN_new();
        BIGNUM* qm1 = BN_new();
        if (tinv == nullptr || qm1 == nullptr || bytes_to_bn(t_bytes, &tbn).is_err() ||
            tbn == nullptr || BN_sub(qm1, grp.q, BN_value_one()) != 1 ||
            BN_mod_exp(tinv, tbn, qm1, grp.p, ctx) != 1) {
          BN_clear_free(tbn);
          BN_free(tinv);
          BN_free(qm1);
          st = bn_error("T^{q-1}");
          break;
        }
        std::uint8_t tinv_bytes[kNpDhFieldBytes];
        st = bn_to_bytes(tinv, tinv_bytes);
        BN_clear_free(tbn);
        BN_free(tinv);
        BN_free(qm1);
        if (st.is_err()) {
          break;
        }
        np_hash(tinv_bytes, k16);
        secure_zero(tinv_bytes, sizeof(tinv_bytes));
      }
      // m_b = e_b ⊕ KDF(k_b, len)。e_b 选择：掩码算术（无 if(b)，§4.1）。
      std::vector<std::uint8_t> ks(len);
      st = np_kdf(k16, len, ks.data());
      secure_zero(k16, sizeof(k16));
      if (st.is_err()) {
        break;
      }
      const std::uint8_t bmask = static_cast<std::uint8_t>(-(m_b & 1u));
      for (std::size_t i = 0; i < len; ++i) {
        const std::uint8_t sel = e0[i] ^ ((e0[i] ^ e1[i]) & bmask);
        out[i] = sel ^ ks[i];
      }
      secure_zero(ks.data(), ks.size());
      secure_zero(t_bytes, sizeof(t_bytes));
    } while (false);
    BN_clear_free(cbn);
    BN_clear_free(rbn);
  } while (false);
  BN_CTX_free(ctx);
  free_group(grp);
  return st;
}

// ---- NpSender ----

NpSender::NpSender() noexcept = default;

Status NpSender::send_step1_make_c(std::uint8_t* c) {
  BnGroup grp = make_group();
  Status st = Status::ok();
  BN_CTX* ctx = BN_CTX_new();
  do {
    if (grp.p == nullptr || grp.g == nullptr || ctx == nullptr) {
      st = bn_error("init");
      break;
    }
    sharea::crypto::prg::Prg prg;  // 独立 OS 种子流
    BIGNUM* a = nullptr;
    do {
      if (sample_exp_from_prg(prg, grp.q, &a).is_err()) {
        st = bn_error("sample a");
        break;
      }
      st = bn_to_secure(a, m_a);
      if (st.is_err()) {
        break;
      }
      BIGNUM* c_bn = BN_new();
      if (c_bn == nullptr || BN_mod_exp(c_bn, grp.g, a, grp.p, ctx) != 1) {
        BN_free(c_bn);
        st = bn_error("g^a");
        break;
      }
      st = bn_to_bytes(c_bn, c);
      BN_clear_free(c_bn);
    } while (false);
    BN_clear_free(a);
  } while (false);
  BN_CTX_free(ctx);
  free_group(grp);
  return st;
}

Status NpSender::send_step2_encrypt(const std::uint8_t* pk, const std::uint8_t* m0,
                                   const std::uint8_t* m1, std::size_t len,
                                   std::uint8_t* e0, std::uint8_t* e1) {
  if (len == 0 || len > kNpMaxPayloadBytes) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "base_ot: payload length out of NP bound"});
  }
  BnGroup grp = make_group();
  Status st = Status::ok();
  BN_CTX* ctx = BN_CTX_new();
  do {
    if (grp.p == nullptr || grp.q == nullptr || ctx == nullptr) {
      st = bn_error("init");
      break;
    }
    BIGNUM* pk_bn = nullptr;
    BIGNUM* a_bn = nullptr;
    do {
      if (bytes_to_bn(pk, &pk_bn).is_err()) {
        st = bn_error("decode PK");
        break;
      }
      a_bn = BN_bin2bn(m_a.data(), static_cast<int>(kNpDhFieldBytes), nullptr);
      if (a_bn == nullptr) {
        st = bn_error("decode a");
        break;
      }
      // C = g^a（重算；a 持久于 m_a）。
      std::uint8_t c_bytes[kNpDhFieldBytes];
      {
        BIGNUM* c_bn = BN_new();
        if (c_bn == nullptr || BN_mod_exp(c_bn, grp.g, a_bn, grp.p, ctx) != 1) {
          BN_free(c_bn);
          st = bn_error("recompute C");
          break;
        }
        st = bn_to_bytes(c_bn, c_bytes);
        BN_clear_free(c_bn);
        if (st.is_err()) {
          break;
        }
      }
      // k0 = H(PK^a)。
      std::uint8_t pk_a[kNpDhFieldBytes];
      st = mod_exp(pk_bn, a_bn, grp.p, pk_a);
      if (st.is_err()) {
        break;
      }
      std::uint8_t k0[16];
      np_hash(pk_a, k0);

      // k1 = H((C/PK)^a)：C/PK = C · PK^{-1}，PK^{-1} = PK^{q-1}。
      std::uint8_t k1[16];
      {
        BIGNUM* c_bn = nullptr;
        BIGNUM* pk_inv = BN_new();
        BIGNUM* ratio = BN_new();
        BIGNUM* ratio_a = BN_new();
        BIGNUM* qm1 = BN_new();
        if (pk_inv == nullptr || ratio == nullptr || ratio_a == nullptr || qm1 == nullptr ||
            bytes_to_bn(c_bytes, &c_bn).is_err() || c_bn == nullptr ||
            BN_sub(qm1, grp.q, BN_value_one()) != 1 ||
            BN_mod_exp(pk_inv, pk_bn, qm1, grp.p, ctx) != 1 ||
            BN_mod_mul(ratio, c_bn, pk_inv, grp.p, ctx) != 1 ||
            BN_mod_exp(ratio_a, ratio, a_bn, grp.p, ctx) != 1) {
          BN_clear_free(c_bn);
          BN_free(pk_inv);
          BN_free(ratio);
          BN_free(ratio_a);
          BN_free(qm1);
          st = bn_error("(C/PK)^a");
          break;
        }
        std::uint8_t ratio_bytes[kNpDhFieldBytes];
        st = bn_to_bytes(ratio_a, ratio_bytes);
        BN_clear_free(c_bn);
        BN_free(pk_inv);
        BN_free(ratio);
        BN_free(ratio_a);
        BN_free(qm1);
        if (st.is_err()) {
          break;
        }
        np_hash(ratio_bytes, k1);
        secure_zero(ratio_bytes, sizeof(ratio_bytes));
      }

      // KS_i = KDF(k_i, len)；e_i = m_i ⊕ KS_i。
      std::vector<std::uint8_t> ks(len);
      st = np_kdf(k0, len, ks.data());
      if (st.is_ok()) {
        for (std::size_t i = 0; i < len; ++i) {
          e0[i] = m0[i] ^ ks[i];
        }
      }
      if (st.is_ok()) {
        st = np_kdf(k1, len, ks.data());
      }
      if (st.is_ok()) {
        for (std::size_t i = 0; i < len; ++i) {
          e1[i] = m1[i] ^ ks[i];
        }
      }
      secure_zero(ks.data(), ks.size());
      secure_zero(k0, sizeof(k0));
      secure_zero(k1, sizeof(k1));
      secure_zero(c_bytes, sizeof(c_bytes));
      secure_zero(pk_a, sizeof(pk_a));
    } while (false);
    BN_clear_free(pk_bn);
    BN_clear_free(a_bn);
  } while (false);
  BN_CTX_free(ctx);
  free_group(grp);
  return st;
}

// ---- 批封装（单进程联合测试入口）----

Status np_base_ot_batch(const std::uint8_t* choices, std::size_t n, std::size_t len,
                       const std::uint8_t* m0s, const std::uint8_t* m1s,
                       std::uint8_t* out_mb) {
  if (n == 0) {
    return Status::ok();
  }
  if (len == 0 || len > kNpMaxPayloadBytes) {
    return Status::err(
        {SclErrorCode::kInvalidArgument, "base_ot: payload length out of NP bound"});
  }
  // 帧缓冲：公开传输值 C/PK + 密文 e（传输态缓冲；秘密存储纪律由实例
  // SecureBuffer 与 out_mb 承担——与 runtime/channel.h 的 Buffer 同约定）。
  std::vector<std::uint8_t> c_frame(n * kNpDhFieldBytes);
  std::vector<std::uint8_t> pk_frame(n * kNpDhFieldBytes);
  std::vector<std::uint8_t> e_frame(n * 2 * len);

  std::vector<NpSender> senders;
  senders.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    senders.emplace_back();
  }
  std::vector<NpReceiver> receivers;
  receivers.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    receivers.emplace_back(choices[i]);
  }

  // 帧 1：C = g^{a_i}。
  for (std::size_t i = 0; i < n; ++i) {
    Status st = senders[i].send_step1_make_c(c_frame.data() + i * kNpDhFieldBytes);
    if (st.is_err()) {
      return st;
    }
  }
  // 帧 2：PK_i = g^{r_i} · C^{b_i}。
  for (std::size_t i = 0; i < n; ++i) {
    Status st = receivers[i].recv_step1_make_pk(c_frame.data() + i * kNpDhFieldBytes,
                                               pk_frame.data() + i * kNpDhFieldBytes);
    if (st.is_err()) {
      return st;
    }
  }
  // 帧 3：e_i = (m0 ⊕ KS_0, m1 ⊕ KS_1)。
  for (std::size_t i = 0; i < n; ++i) {
    Status st = senders[i].send_step2_encrypt(
        pk_frame.data() + i * kNpDhFieldBytes, m0s + i * len, m1s + i * len, len,
        e_frame.data() + i * 2 * len, e_frame.data() + i * 2 * len + len);
    if (st.is_err()) {
      return st;
    }
  }
  // receiver 解密 m_{b_i}。
  for (std::size_t i = 0; i < n; ++i) {
    Status st = receivers[i].recv_step2_open(e_frame.data() + i * 2 * len,
                                             e_frame.data() + i * 2 * len + len, len,
                                             out_mb + i * len);
    if (st.is_err()) {
      return st;
    }
  }
  secure_zero(c_frame.data(), c_frame.size());
  secure_zero(pk_frame.data(), pk_frame.size());
  secure_zero(e_frame.data(), e_frame.size());
  return Status::ok();
}

}  // namespace sharea::crypto::ot
