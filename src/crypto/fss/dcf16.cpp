// crypto/fss/dcf16.cpp —— 16-bit DCF Gen/Eval（全遍历测试专用；构造与 dcf.cpp
// 完全一致，仅域宽 16 层；推导/局限注记见 dcf.h 头注）。
#include "crypto/fss/dcf16.h"

#include "crypto/prg/aes_ref.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::fss {

namespace {

// 单块 AES 后端（§7.2 运行时分发——M2-6.3-9 性能优化：NEON/ref）。
auto g_block_fn = sharea::crypto::prg::select_block_backend();

// 布局（与 dcf.cpp 同构；层数 16）。
constexpr std::size_t kWordParty = 0;
constexpr std::size_t kWordSeed = 1;
constexpr std::size_t kWordTinit = 3;
constexpr std::size_t kLayerBase = 4;
constexpr std::size_t kLayerVLOff = 0;
constexpr std::size_t kLayerVROff = 2;
constexpr std::size_t kLayerCOff = 4;
constexpr std::size_t kLayerWLOff = 5;
constexpr std::size_t kLayerWROff = 6;

struct Seed128 {
  std::uint8_t b[16];
};

void words_to_seed(const std::uint64_t* w2, Seed128& s) noexcept {
  for (int i = 0; i < 8; ++i) {
    s.b[i] = static_cast<std::uint8_t>(w2[0] >> (8 * i));
    s.b[8 + i] = static_cast<std::uint8_t>(w2[1] >> (8 * i));
  }
}

void seed_to_words(const Seed128& s, std::uint64_t* w2) noexcept {
  w2[0] = 0;
  w2[1] = 0;
  for (int i = 0; i < 8; ++i) {
    w2[0] |= static_cast<std::uint64_t>(s.b[i]) << (8 * i);
    w2[1] |= static_cast<std::uint64_t>(s.b[8 + i]) << (8 * i);
  }
}

void expand_node(const Seed128& s, Seed128& l, Seed128& r) noexcept {
  namespace prg_ns = sharea::crypto::prg;
  prg_ns::Aes128RoundKeys rk = prg_ns::Aes128RoundKeys::expand(s.b);
  std::uint8_t blk[prg_ns::kAesBlockSize] = {0};
  g_block_fn(rk, blk, l.b);
  blk[0] = 1;
  g_block_fn(rk, blk, r.b);
  secure_zero(blk, sizeof(blk));
}

inline std::uint8_t seed_lsb(const Seed128& s) noexcept { return s.b[0] & 1u; }

std::uint64_t convert(const Seed128& s) noexcept {
  std::uint64_t lo = 0;
  std::uint64_t hi = 0;
  for (int i = 0; i < 8; ++i) {
    lo |= static_cast<std::uint64_t>(s.b[i]) << (8 * i);
    hi |= static_cast<std::uint64_t>(s.b[8 + i]) << (8 * i);
  }
  return lo ^ hi;
}

inline void seed_xor(Seed128& dst, const Seed128& src) noexcept {
  for (int i = 0; i < 16; ++i) {
    dst.b[i] = static_cast<std::uint8_t>(dst.b[i] ^ src.b[i]);
  }
}

inline void seed_mask(Seed128& dst, const Seed128& v, std::uint8_t t) noexcept {
  const std::uint8_t m = static_cast<std::uint8_t>(-(t & 1u));
  for (int i = 0; i < 16; ++i) {
    dst.b[i] = static_cast<std::uint8_t>(dst.b[i] ^ (v.b[i] & m));
  }
}

inline std::uint8_t bit_correct(std::uint8_t a, std::uint8_t b, std::uint8_t t) noexcept {
  return static_cast<std::uint8_t>(a ^ (b & (-(t & 1u))));
}

}  // namespace

Status dcf16_gen(std::uint16_t alpha, std::uint64_t delta,
                sharea::crypto::prg::Prg& prg, Dcf16Key* key0, Dcf16Key* key1) {
  if (key0 == nullptr || key1 == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "dcf16_gen: null key output"});
  }
  sharea::SecretVec w0(dcf16_key_words());
  sharea::SecretVec w1(dcf16_key_words());
  w0[kWordParty] = 0;
  w1[kWordParty] = 1;

  Seed128 s0{};
  Seed128 s1{};
  {
    std::uint64_t sd[4];
    prg.fill(sd, 4);
    for (int i = 0; i < 8; ++i) {
      s0.b[i] = static_cast<std::uint8_t>(sd[0] >> (8 * i));
      s0.b[8 + i] = static_cast<std::uint8_t>(sd[1] >> (8 * i));
      s1.b[i] = static_cast<std::uint8_t>(sd[2] >> (8 * i));
      s1.b[8 + i] = static_cast<std::uint8_t>(sd[3] >> (8 * i));
    }
    secure_zero(sd, sizeof(sd));
  }
  const std::uint8_t t0_init = seed_lsb(s0);
  const std::uint8_t t1_init = static_cast<std::uint8_t>(t0_init ^ 1u);
  w0[kWordTinit] = t0_init;
  w1[kWordTinit] = t1_init;
  seed_to_words(s0, &w0[kWordSeed]);
  seed_to_words(s1, &w1[kWordSeed]);

  {
    std::uint64_t rw[1];
    prg.fill(rw, 1);
    // 输出随机化字：两方**相同**（eval 差 = 0；误取负的教训见 dcf.cpp 注记）。
    w0[dcf16_key_words() - 1] = rw[0];
    w1[dcf16_key_words() - 1] = rw[0];
  }

  Seed128 d{};
  seed_xor(d, s0);
  seed_xor(d, s1);

  Seed128 s_cur0 = s0;
  Seed128 s_cur1 = s1;
  std::uint8_t t_cur0 = t0_init;
  std::uint8_t t_cur1 = t1_init;

  for (std::size_t layer = 0; layer < kDcf16Bits; ++layer) {
    const std::size_t bit_i = kDcf16Bits - 1 - layer;
    const std::uint8_t alpha_i = static_cast<std::uint8_t>((alpha >> bit_i) & 1u);

    Seed128 l0{}, r0{}, l1{}, r1{};
    expand_node(s_cur0, l0, r0);
    expand_node(s_cur1, l1, r1);

    const Seed128* keep0 = (alpha_i == 0) ? &l0 : &r0;
    const Seed128* keep1 = (alpha_i == 0) ? &l1 : &r1;
    const Seed128* lose0 = (alpha_i == 0) ? &r0 : &l0;
    const Seed128* lose1 = (alpha_i == 0) ? &r1 : &l1;

    Seed128 v_keep{};
    seed_xor(v_keep, *keep0);
    seed_xor(v_keep, *keep1);
    seed_xor(v_keep, d);
    Seed128 v_lose{};
    seed_xor(v_lose, *lose0);
    seed_xor(v_lose, *lose1);

    const std::uint8_t c_keep =
        static_cast<std::uint8_t>(seed_lsb(*keep0) ^ seed_lsb(*keep1) ^ 1u);
    const std::uint8_t c_lose =
        static_cast<std::uint8_t>(seed_lsb(*lose0) ^ seed_lsb(*lose1));

    Seed128 nk0 = *keep0;
    Seed128 nk1 = *keep1;
    seed_mask(nk0, v_keep, t_cur0);
    seed_mask(nk1, v_keep, t_cur1);
    const std::uint8_t nt0 = bit_correct(seed_lsb(*keep0), c_keep, t_cur0);
    const std::uint8_t nt1 = bit_correct(seed_lsb(*keep1), c_keep, t_cur1);

    Seed128 nl0 = *lose0;
    Seed128 nl1 = *lose1;
    seed_mask(nl0, v_lose, t_cur0);
    seed_mask(nl1, v_lose, t_cur1);
    static_cast<void>(nl0);
    static_cast<void>(nl1);

    // W 配平（推导同 dcf.cpp）。
    // SCL_WRAPAROUND: 环减法/乘法，有意环绕。
    const std::uint64_t tdiff =
        static_cast<std::uint64_t>(t_cur0) - static_cast<std::uint64_t>(t_cur1);
    const std::uint64_t conv_diff = convert(nk0) - convert(nk1);
    const std::uint64_t w_keep = (0 - conv_diff) * tdiff;
    const std::uint64_t target = (alpha_i != 0) ? delta : 0;
    const std::uint64_t w_lose = target * tdiff;

    const std::size_t base = kLayerBase + layer * kDcf16LayerWords;
    std::uint64_t vwk[2];
    std::uint64_t vwl[2];
    seed_to_words(v_keep, vwk);
    seed_to_words(v_lose, vwl);
    const bool keep_is_left = (alpha_i == 0);
    w0[base + kLayerVLOff] = keep_is_left ? vwk[0] : vwl[0];
    w0[base + kLayerVLOff + 1] = keep_is_left ? vwk[1] : vwl[1];
    w0[base + kLayerVROff] = keep_is_left ? vwl[0] : vwk[0];
    w0[base + kLayerVROff + 1] = keep_is_left ? vwl[1] : vwk[1];
    w0[base + kLayerCOff] =
        (alpha_i == 0)
            ? (static_cast<std::uint64_t>(c_keep & 0xFFu) |
               (static_cast<std::uint64_t>(c_lose & 0xFFu) << 8))
            : (static_cast<std::uint64_t>(c_lose & 0xFFu) |
               (static_cast<std::uint64_t>(c_keep & 0xFFu) << 8));
    w0[base + kLayerWLOff] = (alpha_i == 0) ? w_keep : w_lose;
    w0[base + kLayerWROff] = (alpha_i == 0) ? w_lose : w_keep;
    for (std::size_t k = 0; k < kDcf16LayerWords; ++k) {
      w1[base + k] = w0[base + k];
    }

    s_cur0 = nk0;
    s_cur1 = nk1;
    t_cur0 = nt0;
    t_cur1 = nt1;
  }

  *key0 = Dcf16Key(std::move(w0));
  *key1 = Dcf16Key(std::move(w1));
  return Status::ok();
}

std::uint64_t dcf16_eval(const Dcf16Key& key, std::uint16_t x) noexcept {
  const sharea::SecretVec& w = key.words();

  Seed128 s{};
  words_to_seed(&w[kWordSeed], s);
  std::uint8_t t = static_cast<std::uint8_t>(w[kWordTinit] & 1u);

  std::uint64_t acc = w[dcf16_key_words() - 1];

  for (std::size_t layer = 0; layer < kDcf16Bits; ++layer) {
    const std::size_t bit_i = kDcf16Bits - 1 - layer;
    const std::uint8_t xi = static_cast<std::uint8_t>((x >> bit_i) & 1u);
    const std::uint8_t xmask = static_cast<std::uint8_t>(-(xi & 1u));

    Seed128 l{}, r{};
    expand_node(s, l, r);
    Seed128 raw{};
    for (int i = 0; i < 16; ++i) {
      raw.b[i] = static_cast<std::uint8_t>(l.b[i] ^ ((l.b[i] ^ r.b[i]) & xmask));
    }

    const std::size_t base = kLayerBase + layer * kDcf16LayerWords;
    Seed128 v_l{}, v_r{}, v_dir{};
    words_to_seed(&w[base + kLayerVLOff], v_l);
    words_to_seed(&w[base + kLayerVROff], v_r);
    for (int i = 0; i < 16; ++i) {
      v_dir.b[i] =
          static_cast<std::uint8_t>(v_l.b[i] ^ ((v_l.b[i] ^ v_r.b[i]) & xmask));
    }
    const std::uint8_t c_l = static_cast<std::uint8_t>(w[base + kLayerCOff] & 0xFFu);
    const std::uint8_t c_r =
        static_cast<std::uint8_t>((w[base + kLayerCOff] >> 8) & 0xFFu);
    const std::uint8_t c_dir =
        static_cast<std::uint8_t>(c_l ^ ((c_l ^ c_r) & xmask));
    const std::uint64_t w_l = w[base + kLayerWLOff];
    const std::uint64_t w_r = w[base + kLayerWROff];
    const std::uint64_t w_dir =
        w_l ^ ((w_l ^ w_r) & static_cast<std::uint64_t>(0 - static_cast<std::uint64_t>(xi & 1u)));

    Seed128 s2 = raw;
    seed_mask(s2, v_dir, t);
    const std::uint8_t t2 = bit_correct(seed_lsb(raw), c_dir, t);

    // SCL_WRAPAROUND: Z_{2^64} 环加法，有意环绕（development-plan §2.1）。
    acc = acc + convert(s2) + w_dir * static_cast<std::uint64_t>(t & 1u);

    s = s2;
    t = t2;
  }
  return acc;
}

}  // namespace sharea::crypto::fss
