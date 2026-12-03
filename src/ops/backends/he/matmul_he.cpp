// ops/backends/he/matmul_he.cpp —— MatMul-HE 后端实现（development-plan.md §6.3-3；
// 协议/值域契约见 matmul_he.h 头注）
#include "ops/backends/he/matmul_he.h"

#include <cstring>
#include <utility>

#include "crypto/prg/prg.h"
#include "ops/matmul/matmul.h"  // MatMulShape（bind 的 params 类型）
#include "registry/backend.h"   // SCL_REGISTER_BACKEND（仅 .cpp，§4.7）
#include "runtime/channel.h"

namespace sharea::ops::backends {

namespace {

// 本后端值域契约常量（头注"值域契约"节）：|x|、|W| < 2^20（定点值域）；
// x 份额 = x + mask，|x_share| < 2^21（有界 mask 域——份额的界是值+mask）。
// kValLimit 用于 x 份额检查（2^21）；kWLimit 用于 W 明文检查（2^20）。
constexpr std::int64_t kValLimit = std::int64_t(1) << 21;
constexpr std::int64_t kWLimit = std::int64_t(1) << 20;

// 有界值域检查（返回首个超域索引；索引是公开元数据，§4.8）。
bool value_out_of_domain(const std::uint64_t* v, std::size_t n, std::size_t* first_bad,
                         std::int64_t limit) {
  for (std::size_t i = 0; i < n; ++i) {
    const std::int64_t sv = static_cast<std::int64_t>(v[i]);
    if (sv < -limit || sv > limit) {
      *first_bad = i;
      return true;
    }
  }
  return false;
}

// 后端种子 Prg（固定种子可复现性不适用于协议秘密——种子来自 OS 熵源
// seed_from_os（prg.h §4.3 唯一封装点）；Prg 默认构造即 seed_from_os）。
// 掩码种子经它生成（keygen Prg 流派生，域隔离 §6.1）。
[[nodiscard]] std::unique_ptr<SecretVec> make_mask_seed() {
  auto seed = std::make_unique<SecretVec>(2);  // 16 字节 = 2 环字（§4.2 秘密）
  crypto::prg::Prg seed_prg = crypto::prg::Prg().derive_child(0xBEB0, 0);
  seed_prg.fill(seed->data(), 2);
  return seed;
}

// SecretVec（2 × uint64）→ 16 字节种子指针（Prg 构造契约 uint8[16]；
// 拷贝语义转换——SecretVec 是本后端的秘密存储形态（§4.2），Prg 吃裸指针）。
const std::uint8_t* seed_bytes(const SecretVec& s) {
  return reinterpret_cast<const std::uint8_t*>(s.data());
}

}  // namespace

Status MatMulHeBackend::bind(const void* params) {
  if (params == nullptr) {
    return Status::err({SclErrorCode::kInvalidArgument, "matmul-he bind: null params"});
  }
  const auto* shape = static_cast<const MatMulShape*>(params);
  if (shape->M == 0 || shape->K == 0 || shape->N == 0) {
    return Status::err({SclErrorCode::kInvalidArgument, "matmul-he bind: zero dimension"});
  }
  // 参数选择器预检（K 超打包上限在此报错——延迟到 offline 会浪费密钥协商）。
  auto p = crypto::he::choose_params(shape->K, /*val_bits=*/20);
  if (p.is_err()) {
    return Status::err({SclErrorCode::kUnsupported,
                        "matmul-he bind: K exceeds HE packing capacity"});
  }
  m_m = shape->M;
  m_k = shape->K;
  m_n = shape->N;
  return Status::ok();
}

Status MatMulHeBackend::offline(PartyCtx& ctx, MaterialPool& pool) {
  if (m_m == 0) {
    return Status::err({SclErrorCode::kUnsupported, "matmul-he offline: not bound"});
  }
  (void)pool;  // HE 后端无池化物料（密钥即状态；池化 M3 评估）
  auto p = crypto::he::choose_params(m_k, /*val_bits=*/20);
  if (p.is_err()) {
    return Status::err(p.error());
  }
  m_he = std::make_unique<crypto::he::HeContext>();
  IChannel& ch = ctx.channel();
  if (ctx.is_server()) {
    // server：收 client 公钥 + 掩码种子（client 先 send——通信序对称无死锁）。
    Result<Buffer> pk = ch.recv();
    if (pk.is_err()) {
      return Status::err(pk.error());
    }
    crypto::he::HeBytes pk_bytes(std::move(pk.value()));
    Result<Buffer> seed_buf = ch.recv();
    if (seed_buf.is_err()) {
      return Status::err(seed_buf.error());
    }
    if (seed_buf.value().size() != 16) {
      return Status::err({SclErrorCode::kChannelClosed, "matmul-he offline: bad seed frame"});
    }
    m_seed = std::make_unique<SecretVec>(2);
    std::memcpy(m_seed->data(), seed_buf.value().data(), 16);
    auto st = m_he->from_public_only(p.value(), pk_bytes, seed_bytes(*m_seed));
    if (st.is_err()) {
      return st;
    }
  } else {
    // client：掩码种子（OS 熵源 Prg 生成）→ keygen → 公钥上行。
    m_seed = make_mask_seed();
    auto st = m_he->keygen(p.value(), seed_bytes(*m_seed));
    if (st.is_err()) {
      return st;
    }
    auto pk_bytes = m_he->export_public_key();
    if (pk_bytes.is_err()) {
      return Status::err(pk_bytes.error());
    }
    ch.send(Buffer(std::move(pk_bytes.value())));
    // 掩码种子上行（16B 明文帧——头注限制声明）。SecretVec 是 2×uint64
    // = 16 字节；Buffer 是 vector<uint8_t>——经字节指针构造（非迭代器对，
    // 避免迭代器按 uint64 元素拷贝产出 2 元素 vector）。
    Buffer seed_frame(16);
    std::memcpy(seed_frame.data(), m_seed->data(), 16);
    ch.send(std::move(seed_frame));
  }
  m_offline_done = true;
  return Status::ok();
}

Result<std::vector<Share>> MatMulHeBackend::online(PartyCtx& ctx, const InputArg* args,
                                                    std::size_t n) {
  if (m_m == 0 || !m_offline_done) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "matmul-he online: not bound/no offline"});
  }
  if (n != 2 || args == nullptr) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "matmul-he online: expects 2 inputs"});
  }
  const std::size_t mk = static_cast<std::size_t>(m_m) * m_k;
  const std::size_t kn = static_cast<std::size_t>(m_k) * m_n;
  const std::size_t mn = static_cast<std::size_t>(m_m) * m_n;

  // ---- 输入形态展开（分支于公开元数据 kind/角色，SCL_CT_PUB）----
  if (args[0].kind != InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported, "matmul-he online: x must be kShare"});
  }
  auto x_share = args[0].share.as_z64_plain();
  if (x_share.is_err()) {
    return Result<std::vector<Share>>::err(x_share.error());
  }
  const std::uint64_t* x_this = x_share.value().data();

  // 值域契约（头注）：x 份额元素有界（调用方有界 mask 拆分域）。
  {
    std::size_t first_bad = 0;
    if (value_out_of_domain(x_this, mk, &first_bad, kValLimit)) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInvalidArgument, "matmul-he online: x share out of value domain"});
    }
  }

  // W：仅 server kLocalPlain（头注 W kShare 语义节——kShare 契约收紧，
  // 审计修复：server 拿 <W>_s 当全量 W 是正确性 bug，M2 参考实现拒绝）。
  if (args[1].kind == InputKind::kShare) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kUnsupported,
         "matmul-he online: W kShare unsupported (kLocalPlain only, M3 ciphertext x ciphertext)"});
  }
  if (args[1].kind != InputKind::kLocalPlain) {
    return Result<std::vector<Share>>::err(
        {SclErrorCode::kInvalidArgument, "matmul-he online: W must be kLocalPlain"});
  }
  const std::uint64_t* w_this = args[1].plain;
  // server 消费 W 明文（值域检查）；client 不消费（W 明文绝不上信道——
  // client 侧占位指针不访问，值域检查跳过）。
  if (ctx.is_server()) {
    std::size_t first_bad = 0;
    if (value_out_of_domain(w_this, kn, &first_bad, kWLimit)) {
      return Result<std::vector<Share>>::err(
          {SclErrorCode::kInvalidArgument, "matmul-he online: W out of value domain"});
    }
  }

  IChannel& ch = ctx.channel();
  SecretVec y(mn);
  std::vector<std::int64_t> row(m_k);
  std::vector<std::int64_t> w_int(kn);  // W 有界整数形态（HeContext 契约：
                                        // 值域检查已过，cast 保序——int64 承载
                                        // 有界定点值）
  for (std::size_t i = 0; i < kn; ++i) {
    w_int[i] = static_cast<std::int64_t>(w_this[i]);
  }

  if (ctx.is_server()) {
    for (std::size_t i = 0; i < m_m; ++i) {
      // 收行密文 → 同态乘 + 掩码（批数个结果密文）→ 逐批回传。
      Result<Buffer> ct_buf = ch.recv();
      if (ct_buf.is_err()) {
        return Result<std::vector<Share>>::err(ct_buf.error());
      }
      std::vector<crypto::he::HeBytes> out_cts;
      std::vector<std::uint64_t> mask_share;
      auto st = m_he->matmul_row(crypto::he::HeBytes(std::move(ct_buf.value())),
                                 w_int.data(), m_k, m_n, seed_bytes(*m_seed),
                                 &out_cts, &mask_share);
      if (st.is_err()) {
        return Result<std::vector<Share>>::err(st.error());
      }
      for (auto& ct : out_cts) {
        ch.send(Buffer(std::move(ct)));
      }
      // server y 份额 = <x>_s·W − m_j（整数积 mod 2^64——环积语义；
      // 掩码份额经 Z64 取负已并入 mask_share（server 份额 = −m_j——
      // 与 <x>_s·W 相加即 <x>_s·W − m_j））。
      for (std::size_t j = 0; j < m_n; ++j) {
        std::uint64_t acc = 0;
        for (std::size_t kk = 0; kk < m_k; ++kk) {
          // SCL_WRAPAROUND: 环乘加（<x>_s 份额 × W 本地积），有意环绕。
          acc += x_this[i * m_k + kk] * w_this[kk * m_n + j];
        }
        // SCL_WRAPAROUND: 环加法（掩码份额并入），有意环绕。
        y[i * m_n + j] = acc + mask_share[j];
      }
    }
  } else {
    // 批数（client 侧与 server 同一 plan_columns 决策——纯函数，两侧一致）。
    const crypto::he::ColumnBatchPlan plan =
        crypto::he::plan_columns(m_he->params(), m_n);
    for (std::size_t i = 0; i < m_m; ++i) {
      for (std::size_t kk = 0; kk < m_k; ++kk) {
        row[kk] = static_cast<std::int64_t>(x_this[i * m_k + kk]);
      }
      auto ct = m_he->encrypt_row(row.data(), m_k);
      if (ct.is_err()) {
        return Result<std::vector<Share>>::err(ct.error());
      }
      ch.send(Buffer(std::move(ct.value())));
      std::vector<crypto::he::HeBytes> res_cts;
      res_cts.reserve(plan.batches);
      for (std::size_t b = 0; b < plan.batches; ++b) {
        Result<Buffer> res_buf = ch.recv();
        if (res_buf.is_err()) {
          return Result<std::vector<Share>>::err(res_buf.error());
        }
        res_cts.push_back(crypto::he::HeBytes(std::move(res_buf.value())));
      }
      // 解密 + 掩码消除（头注掩码种子节：client 本地 Prg 同流再生 m_j，
      // 输出直接是 <x>_c·W 的行内积——client y 份额）。
      auto yrow = m_he->decrypt_row(res_cts, m_n, seed_bytes(*m_seed));
      if (yrow.is_err()) {
        return Result<std::vector<Share>>::err(yrow.error());
      }
      for (std::size_t j = 0; j < m_n; ++j) {
        y[i * m_n + j] = yrow.value()[j];
      }
    }
  }

  std::vector<Share> out;
  out.reserve(1);
  out.push_back(Share(AdditiveShareZ64Plain(std::move(y))));
  return Result<std::vector<Share>>::ok(std::move(out));
}

BackendMeta MatMulHeBackend::meta() const {
  BackendMeta m;
  m.id = BackendId{"matmul", "he"};
  m.security = SecurityLevel::kSemiHonest;
  m.auth_compat = AuthId::kPlain;
  // CostModel 校准（债务批次 3，backend.h 注记语义）。
  // 数据源：NCS aarch64 run_pair 语义一次性探针（64x64x64：online_bytes
  // =268449920、offline_bytes=2359425、online≈28.4 s；SimChannel 双方合计，
  // SCHEMA.md §4 口径；探针非入库驱动——bench_matmul/bench_pika_comparison
  // 的 offline 顺序调用（ctx0 完成后再 ctx1）与 he 的 offline 交互序
  // （client 发 pk/seed、server 收）交叉死锁，he 行从未成功入库，实测数字
  // 来自 run_pair 双线程语义探针，2026-12-03）。
  // comm_online：268449920 ÷ 131072（matmul-ot 64³ 同形状，
  // matmul_ncs_aarch64.json）= 2048.0（BFV N=8192 密文帧 vs Beaver e/f
  // 环元素帧——密文体积是通信重负，小形状下 he 通信劣势极大；大 K 打包
  // 后每密文承载 K 元素，通信比随 K 增大而摊薄）。
  // comm_offline：公钥+掩码种子 2359425 B（相对 matmul-ot 离线 0 为
  // 绝对值；系数语义按基线 131072 B 记 18.0）。
  // lat_online：28398692044 ns ÷ 345150 ns（matmul-ot 64³ online 基准）
  // ≈ 82279（aarch64 无硬件 NTT 加速的 SEAL 软实现；64 行加密 × 2 批
  // 同态乘/解密路径主导）。
  m.cost.comm_online = 2048.0;
  m.cost.comm_offline = 18.0;
  m.cost.lat_online = 82279.0;
  m.cost.lat_offline = 0.0;  // 离线 keygen 本地计（不含交互时延；SCHEMA.md §4-4 dealer 同口径）
  return m;
}

}  // namespace sharea::ops::backends

// ---- 静态注册（coding-standard §4.7）----
SCL_REGISTER_BACKEND("matmul", "he", ::sharea::ops::backends::MatMulHeBackend)
