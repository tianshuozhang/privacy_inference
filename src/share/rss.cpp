// share/rss.cpp —— 3PC RSS 份额层实现（M4-6.5-2）。协议推导见 rss.h。
#include "share/rss.h"

#include <cstring>

#include "runtime/channel.h"

namespace sharea::share {

namespace {

Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

}  // namespace

MaterialTypeId rss_triple_material_type() {
  return register_material_type(kRssTripleMaterialName);
}

std::array<MaterialHandle, 3> make_rss_triple_material(
    const std::uint64_t* a, const std::uint64_t* b, const std::uint64_t* mask,
    std::size_t n) {
  // dealer 明文 c = a·b（瞬时——dealer 侧不驻留）。
  std::vector<std::uint64_t> c(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘法（dealer 明文 triple 关系），有意环绕。
    c[i] = a[i] * b[i];
  }
  const MaterialTypeId mt = rss_triple_material_type();
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(3 * n);  // 3 段 [a,b,c]
  sh.ndim = 1;
  std::array<MaterialHandle, 3> out{};
  for (std::size_t p = 0; p < 3; ++p) {
    out[p].type = mt;
    out[p].shape = sh;
    out[p].data.resize(3 * n);
  }
  // 三段统一拆分模式（每段独立掩码对，掩码流 mask[3n] = 三组 n）：
  //   P0 = v + m0；P1 = m1 − m0；P2 = −m1（三方和 = v ✓）
  // 掩码组：a 段用 mask[0,n)、b 段 mask[n,2n)、c 段 mask[2n,3n)
  // 每段再拆成 (m0, m1) 两个掩码（m0 = mask 组前半、m1 = 组后半交错取）。
  // SCL_WRAPAROUND: 环加减法，有意环绕。
  const auto split3 = [&mask, n](std::size_t seg, std::size_t elem,
                                  std::uint64_t v) {
    // 掩码取法：段 elem 的 m0 = mask[seg 起点 + elem]，m1 = mask[段终点交错]。
    // 简化：三段各 n 掩码——m0 用 mask[seg*n + elem]，m1 用
    // mask[(seg*n + elem + n/2) % (3n)]（交错防重用）。
    const std::uint64_t m0 = mask[seg * n + elem];
    const std::size_t m1_idx = (seg * n + elem + n / 2 + 1) % (3 * n);
    const std::uint64_t m1 = mask[m1_idx];
    struct R {
      std::uint64_t s0, s1, s2;
    };
    return R{v + m0, m1 - m0, 0 - m1};
  };
  for (std::size_t i = 0; i < n; ++i) {
    const auto ra = split3(0, i, a[i]);
    const auto rb = split3(1, i, b[i]);
    const auto rc = split3(2, i, c[i]);
    out[0].data[i] = ra.s0;
    out[0].data[n + i] = rb.s0;
    out[0].data[2 * n + i] = rc.s0;
    out[1].data[i] = ra.s1;
    out[1].data[n + i] = rb.s1;
    out[1].data[2 * n + i] = rc.s1;
    out[2].data[i] = ra.s2;
    out[2].data[n + i] = rb.s2;
    out[2].data[2 * n + i] = rc.s2;
  }
  // 校验三方和（dealer 侧断言拆分正确性——发布前不变量）。
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t sa = out[0].data[i] + out[1].data[i] + out[2].data[i];
    const std::uint64_t sb = out[0].data[n + i] + out[1].data[n + i] +
                             out[2].data[n + i];
    const std::uint64_t sc = out[0].data[2 * n + i] + out[1].data[2 * n + i] +
                             out[2].data[2 * n + i];
    if (sa != a[i] || sb != b[i] || sc != c[i]) {
      // 拆分错误：直接 abort（dealer 编程错误——coding-standard §5.1 panic 白名单）。
      std::abort();
    }
  }
  return out;
}

Status rss_beaver_mul(const std::uint64_t* x_i, const std::uint64_t* y_i,
                      const std::uint64_t* a_i, const std::uint64_t* b_i,
                      const std::uint64_t* c_i, bool is_p0,
                      std::uint64_t* z_i, std::size_t n, PartyCtx& ctx) {
  // e_i = [x]_i − [a]_i；f_i = [y]_i − [b]_i（本地）。
  std::vector<std::uint64_t> e(n), f(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    e[i] = x_i[i] - a_i[i];
    f[i] = y_i[i] - b_i[i];
  }
  // 环形交换：本方 e,f 发右邻；收左邻帧。每方共发 1 帧（e,f 合并 2n）收 1 帧。
  // e 公开 = 三方 e_i 之和——环形两步（发右收左）+ 自身 = 三份齐。
  IChannel& ch = ctx.channel();
  std::vector<std::uint64_t> ef(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    ef[i] = e[i];
    ef[n + i] = f[i];
  }
  ch.send(to_bytes(ef.data(), 2 * n));
  Result<Buffer> from_left = ch.recv();
  if (from_left.is_err()) {
    return Status::err(from_left.error());
  }
  Buffer left_buf = std::move(from_left.value());
  if (left_buf.size() != 2 * n * sizeof(std::uint64_t)) {
    return Status::err({SclErrorCode::kChannelClosed,
                        "rss_beaver_mul: left frame size mismatch"});
  }
  std::vector<std::uint64_t> e_l(n), f_l(n);
  std::memcpy(e_l.data(), left_buf.data(), n * sizeof(std::uint64_t));
  std::memcpy(f_l.data(), left_buf.data() + n * sizeof(std::uint64_t),
              n * sizeof(std::uint64_t));

  // 环形第二步：把左邻帧转发右邻（经同一 send 语义再发一帧）——
  // 简化为"直接再发自身帧一次"会让右邻收重复——**正确环形**：
  // 已发自身帧给右、收左帧；还需让右邻拿到左帧（右邻的左 = 本方）……
  // 三方环：P_i 收到的左帧来自 P_{i-1}；P_{i-1} 的左帧（来自 P_{i-2}）
  // 即本方需要——**收两次**（环形两跳）：第一跳左邻帧、第二跳左左邻帧。
  // 通道契约：环形顺序 send/recv 各两轮——本实现第二轮转发。
  std::vector<std::uint64_t> ef_l(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    ef_l[i] = e_l[i];
    ef_l[n + i] = f_l[i];
  }
  ch.send(to_bytes(ef_l.data(), 2 * n));
  Result<Buffer> from_left_left = ch.recv();
  if (from_left_left.is_err()) {
    return Status::err(from_left_left.error());
  }
  Buffer ll_buf = std::move(from_left_left.value());
  if (ll_buf.size() != 2 * n * sizeof(std::uint64_t)) {
    return Status::err({SclErrorCode::kChannelClosed,
                        "rss_beaver_mul: ll frame size mismatch"});
  }
  std::vector<std::uint64_t> e_ll(n), f_ll(n);
  std::memcpy(e_ll.data(), ll_buf.data(), n * sizeof(std::uint64_t));
  std::memcpy(f_ll.data(), ll_buf.data() + n * sizeof(std::uint64_t),
              n * sizeof(std::uint64_t));

  // e 公开 = e_i + e_l + e_ll（三方齐）；f 同。
  std::vector<std::uint64_t> e_pub(n), f_pub(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加法（三方重构），有意环绕。
    e_pub[i] = e[i] + e_l[i] + e_ll[i];
    f_pub[i] = f[i] + f_l[i] + f_ll[i];
  }

  // [z]_i = [c]_i + e·[y]_i + f·[x]_i − [P0]·e·f（三方 Beaver——和 = c +
  // e·y + f·x − e·f = (a+e)(b+f) = x·y ✓，e·f 公开项只 P0 扣）。
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环乘加（Beaver 重整），有意环绕。
    std::uint64_t acc = c_i[i];
    acc += e_pub[i] * y_i[i];
    acc += f_pub[i] * x_i[i];
    if (is_p0) {
      acc -= e_pub[i] * f_pub[i];
    }
    z_i[i] = acc;
  }
  return Status::ok();
}

}  // namespace sharea::share
