// crypto/fss/dcf.cpp —— DCF Gen/Eval 参考实现（development-plan.md §6.1-6；
// coding-standard.md §P6 参考实现式、§4.1 eval CT）
//
// 构造、逐 case 正确性验证与**已知隐私局限**（W_lose ∈ {0,±Δ} 在 Δ 公开时
// 逐层泄露 α_i——修复前仅限功能验证用途）见 dcf.h 头注。
#include "crypto/fss/dcf.h"

#include "crypto/prg/aes_ref.h"
#include "utils/secure_wipe.h"

namespace sharea::crypto::fss {

namespace {

// 单块 AES 后端（§7.2 运行时分发，一次决策——aarch64 → NEON CE；x86 → ref）。
// DCF eval 的逐层 expand 调此函数指针——M2-6.3-9 性能债修复核心：
// 从 ref S-box 查表（~10μs/block）切换到 NEON CE（~20ns/block）。
auto g_block_fn = sharea::crypto::prg::select_block_backend();

// ---- key 布局（与 dcf.h 注记一致）----
constexpr std::size_t kWordParty = 0;
constexpr std::size_t kWordSeed = 1;   // 2 元素（16B）
constexpr std::size_t kWordTinit = 3;
constexpr std::size_t kLayerBase = 4;
constexpr std::size_t kLayerVLOff = 0;  // V_L（2 元素）
constexpr std::size_t kLayerVROff = 2;  // V_R（2 元素）
constexpr std::size_t kLayerCOff = 4;   // c_L | c_R<<8
constexpr std::size_t kLayerWLOff = 5;  // W_L
constexpr std::size_t kLayerWROff = 6;  // W_R

// 节点种子（128-bit）。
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

// PRG₂ expand：L = AES_s(0^16)，R = AES_s(0x01‖0^15)（域分离双块）。
// 经运行时分发后的单块 AES（NEON/ref——M2-6.3-9 性能优化）。
void expand_node(const Seed128& s, Seed128& l, Seed128& r) noexcept {
  namespace prg_ns = sharea::crypto::prg;
  prg_ns::Aes128RoundKeys rk = prg_ns::Aes128RoundKeys::expand(s.b);
  std::uint8_t blk[prg_ns::kAesBlockSize] = {0};
  g_block_fn(rk, blk, l.b);
  blk[0] = 1;
  g_block_fn(rk, blk, r.b);
  secure_zero(blk, sizeof(blk));
}

// LSB（t 位）。
inline std::uint8_t seed_lsb(const Seed128& s) noexcept { return s.b[0] & 1u; }

// Convert：种子 → 环元素（XOR 折叠，固定 64-bit；CT：无秘密分支）。
std::uint64_t convert(const Seed128& s) noexcept {
  std::uint64_t lo = 0;
  std::uint64_t hi = 0;
  for (int i = 0; i < 8; ++i) {
    lo |= static_cast<std::uint64_t>(s.b[i]) << (8 * i);
    hi |= static_cast<std::uint64_t>(s.b[8 + i]) << (8 * i);
  }
  return lo ^ hi;
}

// 种子 ⊕。
inline void seed_xor(Seed128& dst, const Seed128& src) noexcept {
  for (int i = 0; i < 16; ++i) {
    dst.b[i] = static_cast<std::uint8_t>(dst.b[i] ^ src.b[i]);
  }
}

// dst ^= (v & -t)（t 1-bit 掩码；CT）。
inline void seed_mask(Seed128& dst, const Seed128& v, std::uint8_t t) noexcept {
  const std::uint8_t m = static_cast<std::uint8_t>(-(t & 1u));
  for (int i = 0; i < 16; ++i) {
    dst.b[i] = static_cast<std::uint8_t>(dst.b[i] ^ (v.b[i] & m));
  }
}

// c = a ⊕ (t·b)（1-bit 校正；CT）。
inline std::uint8_t bit_correct(std::uint8_t a, std::uint8_t b, std::uint8_t t) noexcept {
  return static_cast<std::uint8_t>(a ^ (b & (-(t & 1u))));
}

}  // namespace

// ---- Gen（沿 α 路径；构造推导见 dcf.h 头注）----

Status dcf_gen(std::uint64_t alpha, std::uint64_t delta,
               sharea::crypto::prg::Prg& prg, DcfKey* key0, DcfKey* key1) {
  if (key0 == nullptr || key1 == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "dcf_gen: null key output"});
  }
  sharea::SecretVec w0(dcf_key_words());
  sharea::SecretVec w1(dcf_key_words());
  w0[kWordParty] = 0;
  w1[kWordParty] = 1;

  // 根种子（两方独立 16B；Prg——唯一随机源）。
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
  // 初始控制位：t0 ⊕ t1 = 1（α 路径"两方不同"不变量）。
  const std::uint8_t t0_init = seed_lsb(s0);
  const std::uint8_t t1_init = static_cast<std::uint8_t>(t0_init ^ 1u);
  w0[kWordTinit] = t0_init;
  w1[kWordTinit] = t1_init;

  seed_to_words(s0, &w0[kWordSeed]);
  seed_to_words(s1, &w1[kWordSeed]);

  // 输出随机化（两方和 = 0）。
  {
    std::uint64_t rw[1];
    prg.fill(rw, 1);
    // 输出随机化字：两方**相同**（eval 差 = 0；此前误写为环取负——
    // 取负使加法份额和为 0，但 eval 语义是减法差，负值差 = 2·rw ≠ 0。
    // NCS 逐层调试定位）。
    w0[dcf_key_words() - 1] = rw[0];
    w1[dcf_key_words() - 1] = rw[0];
  }

  // 根种子差 D（秘密；双方单钥不可见对端状态）。
  Seed128 d{};
  seed_xor(d, s0);
  seed_xor(d, s1);

  Seed128 s_cur0 = s0;
  Seed128 s_cur1 = s1;
  std::uint8_t t_cur0 = t0_init;
  std::uint8_t t_cur1 = t1_init;

  for (std::size_t layer = 0; layer < kDcfBits; ++layer) {
    const std::size_t bit_i = kDcfBits - 1 - layer;  // MSB-first
    const std::uint8_t alpha_i = static_cast<std::uint8_t>((alpha >> bit_i) & 1u);

    Seed128 l0{}, r0{}, l1{}, r1{};
    expand_node(s_cur0, l0, r0);
    expand_node(s_cur1, l1, r1);

    // keep = α_i 方向；lose = ¬α_i 方向（Gen 分支于 α——Gen 侧 α 是
    // 本方视角输入（Gen 持 α），非 Eval 秘密路径；分支允许）。
    const Seed128* keep0 = (alpha_i == 0) ? &l0 : &r0;
    const Seed128* keep1 = (alpha_i == 0) ? &l1 : &r1;
    const Seed128* lose0 = (alpha_i == 0) ? &r0 : &l0;
    const Seed128* lose1 = (alpha_i == 0) ? &r1 : &l1;

    // V_keep = keep0 ⊕ keep1 ⊕ D（α 路径种子差恒 D）。
    Seed128 v_keep{};
    seed_xor(v_keep, *keep0);
    seed_xor(v_keep, *keep1);
    seed_xor(v_keep, d);
    // V_lose = lose0 ⊕ lose1（偏差层种子同步）。
    Seed128 v_lose{};
    seed_xor(v_lose, *lose0);
    seed_xor(v_lose, *lose1);

    // c_keep：校正后 t 差维持 1；c_lose：t 同步（差 0）。
    const std::uint8_t c_keep =
        static_cast<std::uint8_t>(seed_lsb(*keep0) ^ seed_lsb(*keep1) ^ 1u);
    const std::uint8_t c_lose =
        static_cast<std::uint8_t>(seed_lsb(*lose0) ^ seed_lsb(*lose1));

    // 下一层状态（keep 路径）：s' = keep ⊕ (t·V_keep)；
    // t' = LSB(keep) ⊕ t·c_keep。
    Seed128 nk0 = *keep0;
    Seed128 nk1 = *keep1;
    seed_mask(nk0, v_keep, t_cur0);
    seed_mask(nk1, v_keep, t_cur1);
    const std::uint8_t nt0 = bit_correct(seed_lsb(*keep0), c_keep, t_cur0);
    const std::uint8_t nt1 = bit_correct(seed_lsb(*keep1), c_keep, t_cur1);

    // 偏差路径预演（文档化：lose 侧状态同步的代数保证在构造推导中，
    // 端到端测试兜底；tl0/tl1 无需显式计算——注释保留推导痕迹）。
    Seed128 nl0 = *lose0;
    Seed128 nl1 = *lose1;
    seed_mask(nl0, v_lose, t_cur0);
    seed_mask(nl1, v_lose, t_cur1);
    static_cast<void>(nl0);
    static_cast<void>(nl1);

    // ---- W 配平（Eval 贡献公式：acc += Convert(s') + W_d·t_prev；
    //      t_prev 差恒 ±1（α 路径上 t0⊕t1=1）——见 dcf.h 头注）----
    // on-path（keep）：贡献差 = [Conv(nk0) − Conv(nk1)] + W_keep·(t0 − t1)
    //   （t 差 = 1）→ 配平 0：W_keep = ∓(Conv(nk0) − Conv(nk1))（符号见下）。
    // 偏差（lose）：s 同步后 Conv 差 = 0；贡献差 = W_lose·(t0 − t1)
    //   → 配平 Δ·[α_i=1]：W_lose = ±Δ·[α_i=1]。
    // **符号推导**：Eval 差定义 = eval0 − eval1（mod 2^64）。t0 ⊕ t1 = 1，
    //   逐层 t0 − t1 = ±1（mod 环）——贡献项 W_d·t_prev 是环乘：
    //   差贡献 = W_d·t0 − W_d·t1 = W_d·(t0 − t1)。
    //   t_prev 差的环语义：t ∈ {0,1} ⊂ Z_{2^64}，t0 − t1 = ±1（一方为 1）。
    //   —— Eval 侧不知哪方为 1（对持钥方是确定值）。Gen 侧确定：
    //   t_cur0、t_cur1 显式在案 ⇒ 精确符号在此定：
    //   keep 配平：W_keep = −(Conv(nk0) − Conv(nk1))·(t0−t1)^{-1}
    //     = −(Conv(nk0) − Conv(nk1))·(t0 − t1)（差 = ±1，逆 = 自身）。
    //   lose 配平：W_lose = Δ·[α_i=1]·(t0 − t1)。
    std::uint64_t tdiff = 0;  // t0 − t1（mod 2^64；±1）
    // SCL_WRAPAROUND: 环减法（t 位差），有意环绕。
    tdiff = static_cast<std::uint64_t>(t_cur0) - static_cast<std::uint64_t>(t_cur1);
    // tdiff ∈ {1, −1}（t0⊕t1=1）；逆 = 自身（±1² = 1 mod 2^64）。
    // SCL_WRAPAROUND: 环减法，有意环绕。
    const std::uint64_t conv_diff = convert(nk0) - convert(nk1);
    // W_keep = −conv_diff · tdiff（配平 on-path 差 0）。
    // SCL_WRAPAROUND: Z_{2^64} 环乘/取负，有意环绕。
    std::uint64_t w_keep = (0 - conv_diff) * tdiff;
    // W_lose = Δ·[α_i=1]·tdiff（配平偏差层差 Δ·[α_i=1]）。
    // SCL_WRAPAROUND: 环乘，有意环绕。
    const std::uint64_t target = (alpha_i != 0) ? delta : 0;
    std::uint64_t w_lose = target * tdiff;
    //（偏差路径的 Conv(nl0)−Conv(nl1) 已由 V_lose 同步保证 = 0：lose0⊕lose1
    //  = V_lose，s_lose' 差 = V_lose ⊕ (t0⊕t1)·V_lose = 0 ✓——头注推导。）

    // 写 key（两份同构；V/c/W 均双方相同——秘密仅在根种子/t_init/输出随机化）。
    // V_L/V_R 按 keep/lose 方向写入：α_i=0 时 L=keep/R=lose；α_i=1 时反。
    const std::size_t base = kLayerBase + layer * kDcfLayerWords;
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
    for (std::size_t k = 0; k < kDcfLayerWords; ++k) {
      w1[base + k] = w0[base + k];
    }

    // 状态推进（α 路径）。
    s_cur0 = nk0;
    s_cur1 = nk1;
    t_cur0 = nt0;
    t_cur1 = nt1;
  }

  *key0 = DcfKey(std::move(w0));
  *key1 = DcfKey(std::move(w1));
  return Status::ok();
}

// ---- Eval（SCL_CT 全系；x 秘密——方向选择全部掩码算术）----

std::uint64_t dcf_eval_words(const std::uint64_t* w, std::uint64_t x) noexcept {
  Seed128 s{};
  words_to_seed(&w[kWordSeed], s);
  std::uint8_t t = static_cast<std::uint8_t>(w[kWordTinit] & 1u);

  // acc 初值：输出随机化份额（两方和 0——不影响差）。
  std::uint64_t acc = w[dcf_key_words() - 1];

  for (std::size_t layer = 0; layer < kDcfBits; ++layer) {
    const std::size_t bit_i = kDcfBits - 1 - layer;
    // x_i：秘密——全程掩码算术（无 if(x_i)，§4.1）。
    const std::uint8_t xi = static_cast<std::uint8_t>((x >> bit_i) & 1u);
    const std::uint8_t xmask = static_cast<std::uint8_t>(-(xi & 1u));

    Seed128 l{}, r{};
    expand_node(s, l, r);
    // raw = child_{x_i}（掩码 cmov：L ⊕ ((L⊕R)&-x_i）——无分支）。
    Seed128 raw{};
    for (int i = 0; i < 16; ++i) {
      raw.b[i] = static_cast<std::uint8_t>(l.b[i] ^ ((l.b[i] ^ r.b[i]) & xmask));
    }

    // CW 读取（layer 公开索引）。
    const std::size_t base = kLayerBase + layer * kDcfLayerWords;
    Seed128 v_l{}, v_r{}, v_dir{};
    words_to_seed(&w[base + kLayerVLOff], v_l);
    words_to_seed(&w[base + kLayerVROff], v_r);
    // V_dir 掩码选择（无 if(xi)）。
    for (int i = 0; i < 16; ++i) {
      v_dir.b[i] =
          static_cast<std::uint8_t>(v_l.b[i] ^ ((v_l.b[i] ^ v_r.b[i]) & xmask));
    }
    const std::uint8_t c_l = static_cast<std::uint8_t>(w[base + kLayerCOff] & 0xFFu);
    const std::uint8_t c_r =
        static_cast<std::uint8_t>((w[base + kLayerCOff] >> 8) & 0xFFu);
    // c_dir 掩码选择。
    const std::uint8_t c_dir =
        static_cast<std::uint8_t>(c_l ^ ((c_l ^ c_r) & xmask));
    const std::uint64_t w_l = w[base + kLayerWLOff];
    const std::uint64_t w_r = w[base + kLayerWROff];
    // w_dir 掩码选择（无 if(xi)）。
    const std::uint64_t w_dir = w_l ^ ((w_l ^ w_r) &
                                       static_cast<std::uint64_t>(0 - static_cast<std::uint64_t>(xi & 1u)));

    // 状态推进：s' = raw ⊕ (t·V_dir)；t' = LSB(raw) ⊕ t·c_dir（掩码）。
    Seed128 s2 = raw;
    seed_mask(s2, v_dir, t);
    const std::uint8_t t2 = bit_correct(seed_lsb(raw), c_dir, t);

    // acc += Convert(s') + W_dir·t（贡献用**本层推进前**的 t——构造关键，
    // dcf.h 头注；Gen 的 W 配平与此对偶）。
    // SCL_WRAPAROUND: Z_{2^64} 环加法，有意环绕（development-plan §2.1）。
    acc = acc + convert(s2) + w_dir * static_cast<std::uint64_t>(t & 1u);

    s = s2;
    t = t2;
  }
  return acc;
}

std::uint64_t dcf_eval(const DcfKey& key, std::uint64_t x) noexcept {
  return dcf_eval_words(key.words().data(), x);
}

}  // namespace sharea::crypto::fss
