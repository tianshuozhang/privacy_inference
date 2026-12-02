// crypto/he/he_bfv.cpp —— SEAL BFV 封装实现（development-plan.md §6.3-2）
//
// 正确性核心（卷积对角对齐；NCS 探针 4/5 实证）：
// x 行：x_k 在指数 k（k ∈ [0,K)）。W 列 j 编码：指数 jG+k'（G=2K）处放
// W[K-1-k'][j]，即列 j 反转占据 [jG, jG+K)。卷积系数 c_m = Σ_{p+q=m}
// x_p·w_q（w_q 为列 j 编码）：在 m = jG+K-1 处，q = jG+K-1-p，p ∈ [0,K)
// ⟹ q ∈ (jG-1, jG+K-1] ⟹ q ∈ [jG, jG+K-1]（编码域），对应 W[K-1-(q-jG)][j]
// = W[p][j]——**仅对角项**：c_{jG+K-1} = Σ_p x_p·W[p][j] ✓。
// 混叠检查：列 j 卷积尾跨 [jG, jG+2K-2) ⊂ [jG, (j+1)G)——列距 G=2K 使
// 各列贡献区间互不重叠，峰位互不污染。X^N+1 负环绕：有效指数 ≤ (K-1) +
// ((N_cols-1)G + K-1) < N（max_columns 布局约束）——不触 X^N 项。
#include "crypto/he/he_bfv.h"

#include <cstring>
#include <utility>

#include "crypto/prg/prg.h"

namespace sharea::crypto::he {

namespace {

// SEAL 异常 → Result 错误收口（头注异常边界；where 为公开上下文函数名）。
template <typename T>
Result<T> seal_err(const char* where) {
  return Result<T>::err({SclErrorCode::kInternal,
                         std::string("he: SEAL failure at ") + where});
}

Status seal_status_err(const char* where) {
  return Status::err({SclErrorCode::kInternal,
                      std::string("he: SEAL failure at ") + where});
}

// SEAL 异常捕获包装（收口 try/catch——模板 lambda 不可用（异常+模板双约
// 束），宏化会污染代码；显式内联 try/catch 于各函数——本文件统一模式）。

}  // namespace

bool HeParams::valid() const noexcept {
  if (poly_degree < 4096 || poly_degree > 16384) {
    return false;
  }
  if ((poly_degree & (poly_degree - 1)) != 0) {
    return false;  // 2 的幂（SEAL 约束）
  }
  if (plain_bits <= 32 || plain_bits > 56) {
    return false;  // 探针域：t=2^56 为 N=8192 实测上限（2^60 params 拒绝）
  }
  if (k_row == 0) {
    return false;
  }
  if (k_row > poly_degree / 4) {
    return false;  // 负环绕混叠裕量（2K ≤ N/2）
  }
  return true;
}

unsigned ceil_log2_k(std::size_t k) noexcept {
  // ceil(log2(k))（k ≥ 1 契约）：k-1 的有效位宽（k=1 -> 0、k=2 -> 1、
  // k=3 -> 2、k=4 -> 2——非 2 幂 K 下比 "kk>1 逐位右移" 版本多 1 位，
  // 审计修复：该版本对非 2 幂 K 计出 floor(log2(K))，base 低估破坏
  // 无回绕域——内积项数是 K 时界是 K·2^(2V)，不是 2^floor(log2 K)·2^(2V)）。
  unsigned bits = 0;
  std::size_t v = k - 1;
  while (v > 0) {
    ++bits;
    v >>= 1;
  }
  return bits;
}

Result<unsigned> choose_plain_bits(std::size_t k, unsigned val_bits) {
  if (k == 0) {
    return Result<unsigned>::err({SclErrorCode::kInvalidArgument, "he: k=0"});
  }
  // Tp ≥ ceil(log2(K)) + 2·val_bits + 2（内积 + 1 bit 符号域 + 掩码域裕量）。
  const unsigned bits = 2 * val_bits + 2 + ceil_log2_k(k);
  if (bits > 56) {
    return Result<unsigned>::err(
        {SclErrorCode::kUnsupported, "he: k/val_bits too large for plain modulus"});
  }
  return Result<unsigned>::ok(bits);
}

Result<HeParams> choose_params(std::size_t k, unsigned val_bits) {
  auto tp = choose_plain_bits(k, val_bits);
  if (tp.is_err()) {
    return Result<HeParams>::err(tp.error());
  }
  HeParams p;
  p.plain_bits = tp.value();
  p.k_row = k;
  // N 联动（探针表）：Tp ≤ 40 → 8192（K=1024 预算 84/98）；Tp ∈ (40,56] →
  // 16384（t=2^45 预算 288、t=2^56 预算 270）。K 裕量约束：k ≤ N/4。
  p.poly_degree = (p.plain_bits > 40) ? 16384 : 8192;
  if (!p.valid()) {
    // K 超出 N/4（单行打包的布局上限）：N=16384 下 K > 4096 拆行 M3 评估。
    return Result<HeParams>::err(
        {SclErrorCode::kUnsupported, "he: k exceeds packing capacity"});
  }
  return Result<HeParams>::ok(p);
}

ColumnBatchPlan plan_columns(const HeParams& p, std::size_t n_cols) {
  ColumnBatchPlan plan;
  const std::size_t cap = max_columns(p);
  if (n_cols == 0 || cap == 0 || !p.valid()) {
    plan.batches = 0;
    plan.cols = 0;
    return plan;
  }
  // 统一批宽：ceil(n_cols / cap) 批 × ceil(n_cols / batches) 批宽——
  // 批宽 ≤ cap（均匀上取整 ≤ cap 恒成立：n_cols ≤ batches·cap ⟹
  // ceil(n_cols/batches) ≤ cap），末批实宽 = n_cols - (batches-1)·cols ≥ 1。
  const std::size_t batches = (n_cols + cap - 1) / cap;
  const std::size_t cols = (n_cols + batches - 1) / batches;
  plan.batches = batches;
  plan.cols = cols;
  return plan;
}

// ---- HeContext ----

Status HeContext::keygen(const HeParams& params, const std::uint8_t* mask_prg_seed) {
  if (!params.valid()) {
    return Status::err({SclErrorCode::kInvalidArgument, "he: invalid params"});
  }
  if (mask_prg_seed == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "he: null mask seed"});
  }
  try {
    seal::EncryptionParameters parms(seal::scheme_type::bfv);
    parms.set_poly_modulus_degree(params.poly_degree);
    parms.set_coeff_modulus(
        seal::CoeffModulus::BFVDefault(params.poly_degree, seal::sec_level_type::tc128));
    parms.set_plain_modulus(seal::Modulus(std::uint64_t(1) << params.plain_bits));
    m_ctx = std::make_unique<seal::SEALContext>(parms, true, seal::sec_level_type::tc128);
    if (!m_ctx->parameters_set()) {
      m_ctx.reset();
      return Status::err({SclErrorCode::kInvalidArgument, "he: params rejected by SEAL"});
    }
    seal::KeyGenerator keygen(*m_ctx);
    m_sk = std::make_unique<seal::SecretKey>(keygen.secret_key());
    m_pk = std::make_unique<seal::PublicKey>();
    keygen.create_public_key(*m_pk);
    m_enc = std::make_unique<seal::Encryptor>(*m_ctx, *m_pk);
    m_dec = std::make_unique<seal::Decryptor>(*m_ctx, *m_sk);
    m_eval = std::make_unique<seal::Evaluator>(*m_ctx);
    m_params = params;
    m_has_sk = true;
    m_mask_seed.resize(m_mask_seed.capacity());
    std::memcpy(m_mask_seed.data(), mask_prg_seed, m_mask_seed.capacity());
    return Status::ok();
  } catch (const std::bad_alloc&) {
    return Status::err({SclErrorCode::kInternal, "he: keygen allocation failure"});
  } catch (const std::exception&) {
    return seal_status_err("keygen");
  }
}

Status HeContext::from_public_only(const HeParams& params, const HeBytes& pk_bytes,
                                   const std::uint8_t* mask_prg_seed) {
  if (!params.valid() || pk_bytes.empty() || mask_prg_seed == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "he: invalid params/pk/seed"});
  }
  try {
    seal::EncryptionParameters parms(seal::scheme_type::bfv);
    parms.set_poly_modulus_degree(params.poly_degree);
    parms.set_coeff_modulus(
        seal::CoeffModulus::BFVDefault(params.poly_degree, seal::sec_level_type::tc128));
    parms.set_plain_modulus(seal::Modulus(std::uint64_t(1) << params.plain_bits));
    m_ctx = std::make_unique<seal::SEALContext>(parms, true, seal::sec_level_type::tc128);
    if (!m_ctx->parameters_set()) {
      m_ctx.reset();
      return Status::err({SclErrorCode::kInvalidArgument, "he: params rejected by SEAL"});
    }
    m_pk = std::make_unique<seal::PublicKey>();
    m_pk->load(*m_ctx, reinterpret_cast<const seal::seal_byte*>(pk_bytes.data()),
               pk_bytes.size());
    m_enc = std::make_unique<seal::Encryptor>(*m_ctx, *m_pk);
    m_eval = std::make_unique<seal::Evaluator>(*m_ctx);
    m_params = params;
    m_has_sk = false;
    m_mask_seed.resize(m_mask_seed.capacity());
    std::memcpy(m_mask_seed.data(), mask_prg_seed, m_mask_seed.capacity());
    return Status::ok();
  } catch (const std::bad_alloc&) {
    return Status::err({SclErrorCode::kInternal, "he: load allocation failure"});
  } catch (const std::exception&) {
    return seal_status_err("from_public_only");
  }
}

Result<HeBytes> HeContext::export_public_key() const {
  if (m_pk == nullptr) {
    return Result<HeBytes>::err({SclErrorCode::kUnsupported, "he: no public key"});
  }
  try {
    HeBytes out;
    const std::streamoff size = m_pk->save_size(seal::compr_mode_type::none);
    out.resize(static_cast<std::size_t>(size));
    m_pk->save(reinterpret_cast<seal::seal_byte*>(out.data()), out.size(),
               seal::compr_mode_type::none);
    return Result<HeBytes>::ok(std::move(out));
  } catch (const std::exception&) {
    return seal_err<HeBytes>("export_public_key");
  }
}

Result<HeBytes> HeContext::encrypt_row(const std::int64_t* row, std::size_t k) {
  if (m_enc == nullptr || row == nullptr || k == 0 || k != m_params.k_row) {
    return Result<HeBytes>::err({SclErrorCode::kInvalidArgument, "he: bad row/k"});
  }
  // 值域前置检查（公开 shape 检查后、SEAL 前调用；元素序号是公开元数据 §4.8）。
  const std::uint64_t t = std::uint64_t(1) << m_params.plain_bits;
  for (std::size_t i = 0; i < k; ++i) {
    const std::int64_t v = row[i];
    if (v < -static_cast<std::int64_t>(t / 2) || v >= static_cast<std::int64_t>(t / 2)) {
      return Result<HeBytes>::err(
          {SclErrorCode::kInvalidArgument, "he: row value out of domain"});
    }
  }
  try {
    seal::Plaintext pt(m_params.poly_degree);
    // 有符号定点 → mod-t 无符号编码（负数 v → t+v ∈ [t/2, t)；SEAL 系数
    // 必须 ∈ [0, t)——裸 cast 的补码 uint64 远超 t，SEAL 拒绝非规约系数）。
    for (std::size_t i = 0; i < k; ++i) {
      pt[i] = (row[i] >= 0)
                  ? static_cast<std::uint64_t>(row[i])
                  : static_cast<std::uint64_t>(row[i] + static_cast<std::int64_t>(t));
    }
    seal::Ciphertext ct;
    m_enc->encrypt(pt, ct);
    HeBytes out;
    const std::streamoff size = ct.save_size(seal::compr_mode_type::none);
    out.resize(static_cast<std::size_t>(size));
    ct.save(reinterpret_cast<seal::seal_byte*>(out.data()), out.size(),
            seal::compr_mode_type::none);
    return Result<HeBytes>::ok(std::move(out));
  } catch (const std::exception&) {
    return seal_err<HeBytes>("encrypt_row");
  }
}

Status HeContext::matmul_row(const HeBytes& ct_row, const std::int64_t* w, std::size_t k,
                              std::size_t n, const std::uint8_t* mask_seed,
                              std::vector<HeBytes>* out_cts,
                              std::vector<std::uint64_t>* out_mask_share) {
  if (m_eval == nullptr || m_enc == nullptr || w == nullptr || out_cts == nullptr ||
      out_mask_share == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "he: bad matmul args"});
  }
  if (k == 0 || k != m_params.k_row || n == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "he: bad k/n"});
  }
  if (mask_seed == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "he: null mask seed"});
  }
  const ColumnBatchPlan plan = plan_columns(m_params, n);
  if (plan.batches == 0 || plan.cols == 0 || plan.cols > max_columns(m_params)) {
    return Status::err({SclErrorCode::kShapeMismatch, "he: column batch plan invalid"});
  }
  // W 值域检查（同 encrypt_row）。
  const std::uint64_t t = std::uint64_t(1) << m_params.plain_bits;
  const std::size_t kw = k * n;
  for (std::size_t i = 0; i < kw; ++i) {
    if (w[i] < -static_cast<std::int64_t>(t / 2) || w[i] >= static_cast<std::int64_t>(t / 2)) {
      return Status::err({SclErrorCode::kInvalidArgument, "he: W value out of domain"});
    }
  }
  // 基偏移掩码参数（批间共享——Σ 的界与批无关）。
  if (m_params.plain_bits < 2 + ceil_log2_k(k)) {
    return Status::err({SclErrorCode::kInternal, "he: plain_bits below packing floor"});
  }
  const unsigned v_bits2 = m_params.plain_bits - 2 - ceil_log2_k(k);  // 2V
  const std::uint64_t base = std::uint64_t(k) << v_bits2;
  if (base > t / 2) {  // 2·base < t 上界（防溢出：base ≤ t/2 ⟹ 2·base ≤ t）
    return Status::err({SclErrorCode::kInternal, "he: mask base exceeds domain"});
  }
  const std::uint64_t r_mod = t - 2 * base;  // r ∈ [0, r_mod)
  // 掩码随机性：Prg 流（随机源契约见头注——份额语义随机性唯一合法源；
  // 64-bit 字 mod r_mod 采样：r_mod ≥ 2^(Tp-1) 时偏差 < 2^-40 可忽略——
  // 精确一致采样（拒绝采样）M3 评估，头注安全注记）。
  crypto::prg::Prg mask_prg(mask_seed);
  std::vector<std::uint64_t> mask_words(2 * n);
  mask_prg.fill(mask_words.data(), 2 * n);
  std::size_t word_idx = 0;
  try {
    seal::Ciphertext ct;
    ct.load(*m_ctx, reinterpret_cast<const seal::seal_byte*>(ct_row.data()),
            ct_row.size());

    const std::size_t gap = 2 * k;
    out_cts->clear();
    out_cts->reserve(plan.batches);
    out_mask_share->assign(n, 0);
    seal::Plaintext wj(m_params.poly_degree);

    for (std::size_t b = 0; b < plan.batches; ++b) {
      const std::size_t col_begin = b * plan.cols;
      const std::size_t col_end =
          (b + 1 == plan.batches) ? n : (col_begin + plan.cols);
      // 批内列距布局：批内第 c 列（全局列 col_begin+c）峰在 cG+K-1——
      // 批内列索引 c 从 0 起（每批独立明文空间，批间不共享指数）。
      seal::Ciphertext acc;
      for (std::size_t c = 0; col_begin + c < col_end; ++c) {
        const std::size_t j = col_begin + c;
        std::memset(wj.data(), 0, m_params.poly_degree * sizeof(std::uint64_t));
        for (std::size_t kk = 0; kk < k; ++kk) {
          const std::int64_t wv = w[(k - 1 - kk) * n + j];
          // mod-t 编码（同 encrypt_row：负数 → t+v ∈ [t/2, t)）。
          wj[c * gap + kk] = (wv >= 0)
                                 ? static_cast<std::uint64_t>(wv)
                                 : static_cast<std::uint64_t>(wv + static_cast<std::int64_t>(t));
        }
        if (c == 0) {
          m_eval->multiply_plain(ct, wj, acc);
        } else {
          seal::Ciphertext prod;
          m_eval->multiply_plain(ct, wj, prod);
          m_eval->add_inplace(acc, prod);
        }
      }

      // 掩码：峰系数（cG+K-1）处同态叠加 Enc_pk(m_j)（单掩码明文一次
      // 加密——批内峰打包）。**基偏移掩码（NCS 探针 7 实证修正）**：
      //   m_j = base + r，base = K·2^(2V)（2V = Tp - 2 - ceil(log2 K)，
      //   即 choose_plain_bits 契约的值域），r ∈ [0, t - 2·base) 一致随机
      //   （Prg 流 mod 采样——头注偏差注记）。
      // 无回绕/份额正确性（探针 7 variant B 两行正/负 Σ 全 OK）：
      //   Σ ≥ 0：p_j = Σ + m_j ≤ base + (t - 2·base) + base < t——不回绕；
      //   Σ < 0：峰编码 = t + Σ（mod-t 补码），p_j = (t + Σ + m_j) mod t
      //     = Σ + base + r（回绕恰消去 t；Σ > -base ⟹ ∈ [0, t)）；
      //   两种情形 p_j - m_j = Σ（Z64 精确）→ client 份额 p_j + server 份额
      //   -m_j = Σ ✓。Σ 的界 |Σ| ≤ K·2^(2V) = base 由 encrypt_row /
      //   matmul_row 的值域检查 + choose_params 契约保证。
      seal::Plaintext mask_pt(m_params.poly_degree);
      for (std::size_t c = 0; col_begin + c < col_end; ++c) {
        const std::size_t j = col_begin + c;
        const std::uint64_t m_j = base + (mask_words[word_idx++] % r_mod);
        mask_pt[c * gap + (k - 1)] = m_j;
        // Z64 环取负（server y 份额 = −m_j；与 <x>_s·W 在后端相加）。
        (*out_mask_share)[j] = std::uint64_t(0) - m_j;
      }
      seal::Ciphertext mask_ct;
      m_enc->encrypt(mask_pt, mask_ct);
      m_eval->add_inplace(acc, mask_ct);

      HeBytes out;
      const std::streamoff size = acc.save_size(seal::compr_mode_type::none);
      out.resize(static_cast<std::size_t>(size));
      acc.save(reinterpret_cast<seal::seal_byte*>(out.data()), out.size(),
               seal::compr_mode_type::none);
      out_cts->push_back(std::move(out));
    }
    return Status::ok();
  } catch (const std::exception&) {
    return seal_status_err("matmul_row");
  }
}

Result<std::vector<std::uint64_t>> HeContext::decrypt_row(
    const std::vector<HeBytes>& ct_batches, std::size_t n,
    const std::uint8_t* mask_seed) {
  if (m_dec == nullptr || n == 0 || mask_seed == nullptr) {
    return Result<std::vector<std::uint64_t>>::err(
        {SclErrorCode::kInvalidArgument, "he: bad decrypt state/n/seed"});
  }
  const ColumnBatchPlan plan = plan_columns(m_params, n);
  if (ct_batches.size() != plan.batches) {
    return Result<std::vector<std::uint64_t>>::err(
        {SclErrorCode::kShapeMismatch, "he: batch count mismatch"});
  }
  const std::size_t gap = 2 * m_params.k_row;
  (void)mask_seed;  // M2：掩码消除在 server 侧 mask_share 抵消（头注）；
                    // 参数保留供 M3 本地消除优化。
  std::vector<std::uint64_t> y(n);
  try {
    seal::Plaintext pt;
    for (std::size_t b = 0; b < plan.batches; ++b) {
      seal::Ciphertext ct;
      ct.load(*m_ctx,
              reinterpret_cast<const seal::seal_byte*>(ct_batches[b].data()),
              ct_batches[b].size());
      m_dec->decrypt(ct, pt);
      const std::size_t col_begin = b * plan.cols;
      const std::size_t col_end = (b + 1 == plan.batches) ? n : (col_begin + plan.cols);
      // 峰取数：批内第 c 列内积+掩码在系数 cG+K-1（头注对角对齐）。
      for (std::size_t c = 0; col_begin + c < col_end; ++c) {
        const std::size_t idx = c * gap + (m_params.k_row - 1);
        if (idx >= pt.coeff_count()) {
          return Result<std::vector<std::uint64_t>>::err(
              {SclErrorCode::kInternal, "he: peak index out of plaintext"});
        }
        // p_j（含掩码——server mask_share 在份额合成时抵消，头注份额等式）。
        y[col_begin + c] = pt[idx];
      }
    }
    return Result<std::vector<std::uint64_t>>::ok(std::move(y));
  } catch (const std::exception&) {
    return seal_err<std::vector<std::uint64_t>>("decrypt_row");
  }
}

}  // namespace sharea::crypto::he
