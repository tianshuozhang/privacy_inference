// share/rss.cpp —— 3PC RSS 份额层实现（M4-6.5-2）。协议推导见 rss.h。
#include "share/rss.h"

#include <cstring>
#include <string>
#include <utility>
#include <vector>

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
  // 双通道前置检查（3PC 拓扑必备——2PC 缺省构造无 channel2 是编程错误）。
  if (!ctx.has_channel2()) {
    return Status::err({SclErrorCode::kInvalidArgument,
                        "rss_beaver_mul: 3PC requires dual-channel PartyCtx "
                        "(channel2 unset -- see share/rss.h topology note)"});
  }
  IChannel& ch_right = ctx.channel();   // P_i -> P_{i+1 mod 3}
  IChannel& ch_left = ctx.channel2();   // P_i -> P_{i+2 mod 3}

  // e_i = [x]_i − [a]_i；f_i = [y]_i − [b]_i（本地）。
  std::vector<std::uint64_t> e(n), f(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环减法，有意环绕。
    e[i] = x_i[i] - a_i[i];
    f[i] = y_i[i] - b_i[i];
  }
  std::vector<std::uint64_t> ef(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    ef[i] = e[i];
    ef[n + i] = f[i];
  }

  // ---- 帧序 ①②：广播（ef_i 发两个对端；send 非阻塞——先发后收无环等）。
  const Buffer ef_frame = to_bytes(ef.data(), 2 * n);
  ch_right.send(ef_frame);
  ch_left.send(ef_frame);

  // ---- 帧序 ③④：收两个对端的广播帧。
  // 右通道收 = P_{i+1} 经其左通道（(i+1, i+3≡i) 对）发来的 ef_{i+1}；
  // 左通道收 = P_{i+2} 经其右通道（(i+2, i) 对？——(i+2)+1 = i 对，即
  // (i+2 -> i) 是 P_{i+2} 的右方向）发来的 ef_{i+2}。
  const auto recv_ef = [&n](IChannel& ch,
                           const char* whence) -> Result<std::vector<std::uint64_t>> {
    Result<Buffer> r = ch.recv();
    if (r.is_err()) {
      return Result<std::vector<std::uint64_t>>::err(r.error());
    }
    Buffer buf = std::move(r.value());
    if (buf.size() != 2 * n * sizeof(std::uint64_t)) {
      return Result<std::vector<std::uint64_t>>::err(
          {SclErrorCode::kChannelClosed,
           std::string("rss_beaver_mul: ") + whence + " frame size mismatch"});
    }
    std::vector<std::uint64_t> out(2 * n);
    std::memcpy(out.data(), buf.data(), 2 * n * sizeof(std::uint64_t));
    return Result<std::vector<std::uint64_t>>::ok(std::move(out));
  };
  auto ef_right_r = recv_ef(ch_right, "right");
  if (ef_right_r.is_err()) {
    return Status::err(ef_right_r.error());
  }
  auto ef_left_r = recv_ef(ch_left, "left");
  if (ef_left_r.is_err()) {
    return Status::err(ef_left_r.error());
  }
  std::vector<std::uint64_t> ef_next = std::move(ef_right_r.value());  // ef_{i+1}
  std::vector<std::uint64_t> ef_prev = std::move(ef_left_r.value());   // ef_{i+2}

  // ---- 帧序 ⑤⑥：校验回发轮（帧序表见 rss.h；三方一致性检测锚）。
  // ⑤ 把 ③④ 收到的两帧**原路回发**（ef_next 回 ch_right 给 P_{i+1}、
  // ef_prev 回 ch_left 给 P_{i+2}——回发帧 = 本方收到的对端广播原样）；
  // ⑥ 在两通道收到的回发帧应都等于**本方自己的原始广播 ef_i**
  //（推导见 rss.h ⑥ 校验锚——pair(i,i+1) 上 P_i 回发 ef_{i+1}，
  //  P_{i+1} 收到的即自己广播的回发副本）。send 非阻塞先行——无环等待。
  ch_right.send(to_bytes(ef_next.data(), 2 * n));
  ch_left.send(to_bytes(ef_prev.data(), 2 * n));
  auto echo_right_r = recv_ef(ch_right, "echo-right");
  if (echo_right_r.is_err()) {
    return Status::err(echo_right_r.error());
  }
  auto echo_left_r = recv_ef(ch_left, "echo-left");
  if (echo_left_r.is_err()) {
    return Status::err(echo_left_r.error());
  }
  std::vector<std::uint64_t> echo_right = std::move(echo_right_r.value());
  std::vector<std::uint64_t> echo_left = std::move(echo_left_r.value());

  // ⑥ 校验：两通道的回发帧都应等于本方原始广播 ef_i（rss.h 校验锚）。
  // 检出面：本方广播被篡改 → 自己 echo 不等 ef（a 面）；本方收到的帧被
  // 篡改 → ⑤ 回发的是篡改帧 → 发送方 echo 不等其原始广播（b 面）。
  // 任一通道帧被篡改必被至少一方检出（TamperChannel 用例的检测点）。
  for (std::size_t k = 0; k < 2 * n; ++k) {
    if (echo_right[k] != ef[k] || echo_left[k] != ef[k]) {
      // 检出消息不含差值内容（§4.8 口径）。
      return Status::err({SclErrorCode::kVerificationFailed,
                          "rss_beaver_mul: echo round mismatch (frame tamper "
                          "detected)"});
    }
  }

  // e 公开 = e_i + e_{i+1} + e_{i+2}（广播后每方三方齐——本方 ef +
  // ef_next + ef_prev 的前半 e、后半 f）；f 同。
  std::vector<std::uint64_t> e_pub(n), f_pub(n);
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加法（三方重构），有意环绕。
    e_pub[i] = ef[i] + ef_next[i] + ef_prev[i];
    f_pub[i] = ef[n + i] + ef_next[n + i] + ef_prev[n + i];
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
