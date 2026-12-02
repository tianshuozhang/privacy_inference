// share/mac.cpp —— SPDZ MAC 认证层实现（M4-6.5-1）。协议/布局推导见 mac.h。
#include "share/mac.h"

#include <cstring>

#include "runtime/channel.h"
#include "utils/secure_wipe.h"

namespace sharea::share {

namespace {

// 序列化：uint64 数组 <-> Buffer（小端平台字节序，truncation.cpp 同口径）。
Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

}  // namespace

MaterialTypeId mac_material_type() {
  return register_material_type(kMacMaterialName);
}

std::pair<MacShare, MacShare> split_secret_mac(
    const std::uint64_t* x, const std::uint64_t* alpha,
    const std::uint64_t* data_mask, const std::uint64_t* mac_mask,
    std::size_t n) {
  // m_i = α·x_i（dealer 明文计算——α 在 dealer 侧，§4.2：mac 中间值擦除）。
  std::vector<std::uint64_t> m(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘法（dealer 侧明文 MAC 值计算），有意环绕。
    m[i] = alpha[i] * x[i];
  }
  MacShare sa, sb;
  SecretVec pa(2 * n), pb(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加减法（份额拆分），有意环绕。
    pa[i] = x[i] + data_mask[i];        // <x>_0
    pb[i] = 0 - data_mask[i];           // <x>_1
    pa[n + i] = m[i] + mac_mask[i];     // <m>_0
    pb[n + i] = 0 - mac_mask[i];        // <m>_1
  }
  sa = MacShare(std::move(pa));
  sb = MacShare(std::move(pb));
  secure_zero(m.data(), m.size() * sizeof(std::uint64_t));
  return {std::move(sa), std::move(sb)};
}

MacShare mac_add(const MacShare& a, const MacShare& b) {
  const std::size_t n2 = a.size();
  SecretVec out(n2);
  const std::uint64_t* da = a.data();
  const std::uint64_t* db = b.data();
  for (std::size_t i = 0; i < n2; ++i) {
    // SCL_WRAPAROUND: 环加法（数据段+MAC 段两段同式），有意环绕。
    out[i] = da[i] + db[i];
  }
  return MacShare(std::move(out));
}

MacShare mac_scale_public(const MacShare& a, std::uint64_t c, bool is_p0) {
  const std::size_t n2 = a.size();
  SecretVec out(n2);
  const std::uint64_t* da = a.data();
  // 公开常数乘：份额直乘双方保持和 = c·x；MAC 段同乘保持关系。
  // is_p0 语义口径：本函数的"单方承担"针对**份额加公开常数**场景；
  // 乘以公开常数 c 双方同乘即正确（和 = c·(份额和)）。is_p0 参数保留
  // 供调用方对称传入（当前实现不使用——如实注明，防误用注释锚定）。
  (void)is_p0;
  for (std::size_t i = 0; i < n2; ++i) {
    // SCL_WRAPAROUND: 环乘法（公开常数数乘两段同式），有意环绕。
    out[i] = da[i] * c;
  }
  return MacShare(std::move(out));
}

Status check_mac(const std::uint64_t* x_share, const std::uint64_t* mac_share,
                 const std::uint64_t* alpha_share, std::uint64_t r,
                 std::size_t n, PartyCtx& ctx) {
  // 1) 双方交换 c_i = r·<x>_i、g_i = r·<m>_i（一轮，合并单帧 2n 元素）。
  std::vector<std::uint64_t> mine(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘法（公开挑战 r 数乘份额），有意环绕。
    mine[i] = r * x_share[i];
    mine[n + i] = r * mac_share[i];
  }
  IChannel& ch = ctx.channel();
  ch.send(to_bytes(mine.data(), 2 * n));
  Result<Buffer> peer_result = ch.recv();
  if (peer_result.is_err()) {
    return Status::err(peer_result.error());
  }
  Buffer peer_buf = std::move(peer_result.value());
  if (peer_buf.size() != 2 * n * sizeof(std::uint64_t)) {
    return Status::err({SclErrorCode::kChannelClosed,
                        "check_mac: peer frame size mismatch"});
  }
  std::vector<std::uint64_t> peer(2 * n);
  std::memcpy(peer.data(), peer_buf.data(), peer_buf.size());
  // 公开重构：c = r·x、g = r·m。
  std::vector<std::uint64_t> c(n), g(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加法（公开重构），有意环绕。
    c[i] = mine[i] + peer[i];
    g[i] = mine[n + i] + peer[n + i];
  }

  // 2) 交换 t_i = <α>_i · c[i]（第二轮内嵌同帧：逐元素 α 份额乘公开 c）。
  //    校验 g_i == t_0 + t_1（= α·c）。α 份额逐元素（dealer 可发 n 份或
  //    单份广播——契约：alpha_share 数组长度 n，逐元素对应）。
  std::vector<std::uint64_t> t_mine(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘法（α 份额 × 公开 c），有意环绕。
    t_mine[i] = alpha_share[i] * c[i];
  }
  ch.send(to_bytes(t_mine.data(), n));
  Result<Buffer> t_peer_result = ch.recv();
  if (t_peer_result.is_err()) {
    return Status::err(t_peer_result.error());
  }
  Buffer t_peer_buf = std::move(t_peer_result.value());
  if (t_peer_buf.size() != n * sizeof(std::uint64_t)) {
    return Status::err({SclErrorCode::kChannelClosed,
                        "check_mac: t frame size mismatch"});
  }
  std::vector<std::uint64_t> t_peer(n);
  std::memcpy(t_peer.data(), t_peer_buf.data(), t_peer_buf.size());

  // 3) 校验（失败消息不含差值——§4.8 侧信道口径）。
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加法（α 份额和），有意环绕。
    const std::uint64_t t_sum = t_mine[i] + t_peer[i];
    if (g[i] != t_sum) {
      return Status::err({SclErrorCode::kVerificationFailed,
                          "check_mac: verification failed (mac)"});
    }
  }
  return Status::ok();
}

MacBootstrap make_mac_bootstrap(std::uint64_t seed_lo, std::uint64_t seed_hi) {
  // α 明文只在 dealer 侧瞬时存在：dealer 用种子派生 α 与拆分 mask，
  // 输出两方 α 份额（明文 α 擦除——§4.2）。
  // 派生：FNV 式混合（测试可复现口径；生产用 Prg 流——调用方可换）。
  MacBootstrap out{};
  std::uint64_t alpha = seed_lo * 0x9E3779B97F4A7C15ULL ^ seed_hi;
  alpha ^= alpha >> 31;
  alpha *= 0xBF58476D1CE4E5B9ULL;
  alpha ^= alpha >> 27;
  const std::uint64_t mask = seed_lo ^ (seed_hi << 1) ^ 0x5a5a5a5a5a5a5a5aULL;
  out.alpha[0] = alpha + mask;   // <α>_0
  out.alpha[1] = 0 - mask;       // <α>_1（和 = α）
  // alpha 明文不再持有（局部值自然离开作用域）。
  return out;
}

}  // namespace sharea::share
