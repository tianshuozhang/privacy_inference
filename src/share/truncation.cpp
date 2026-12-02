// share/truncation.cpp —— 概率截断协议实现（development-plan.md §2.2 定稿、§6.1-5）
//
// 路线定稿、协议、正确性/安全性注记见 truncation.h 头注。
#include "share/truncation.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "runtime/channel.h"

namespace sharea::share {

namespace {

// 物料类型名：kTruncPairMaterialName + ".s<值>"（随机域依赖 s，不同 s 不同 id）。
std::string make_trunc_material_name(unsigned s) {
  std::string name(kTruncPairMaterialName);
  name += ".s";
  name += std::to_string(s);
  return name;
}

// 物料 shape：ndim=1，n 元素（与 in.size() 对齐）。
Shape make_trunc_shape(std::size_t n) noexcept {
  Shape sh;
  sh.dims[0] = static_cast<std::uint32_t>(n);
  sh.ndim = 1;
  return sh;
}

// 序列化：份额 uint64 数组 -> 字节 Buffer（小端平台字节序——NCS aarch64 与
// x86 均小端；跨字节序部署 M2 前不存在，TcpChannel 成帧为字节透明传输）。
Buffer to_bytes(const std::uint64_t* v, std::size_t n) {
  Buffer buf(n * sizeof(std::uint64_t));
  std::memcpy(buf.data(), v, n * sizeof(std::uint64_t));
  return buf;
}

}  // namespace

MaterialTypeId trunc_material_type(unsigned s) {
  // 幂等注册：同名返回既有 id（registry/material.h 契约——拆分 TU 场景安全）。
  return register_material_type(make_trunc_material_name(s));
}

Result<AdditiveShare<Z64, Plain>> trunc_share(const AdditiveShare<Z64, Plain>& in,
                                               unsigned s, Party& party,
                                               MaterialPool& pool) {
  if (s > 62) {
    // 公开参数校验（s 是公开值，错误信息含 s 数字不违规 §4.8）。
    return Result<AdditiveShare<Z64, Plain>>::err(
        {SclErrorCode::kInvalidArgument, "trunc_share: s must be in [0, 62]"});
  }
  const std::size_t n = in.size();
  if (n == 0) {
    return Result<AdditiveShare<Z64, Plain>>::ok(AdditiveShare<Z64, Plain>{});
  }

  // 1) 物料：<ρ>_i（随机性经 MaterialPool 类型擦除获得，§5.1-4；share 不
  //    include crypto/prg——依赖方向 check-deps 规则 2）。
  SCL_TRY(auto material, pool.acquire(trunc_material_type(s), make_trunc_shape(n)));
  AdditiveShare<Z64, Plain> rho_share(std::move(material.data));

  // 2) c_i = <x>_i + 2^s·<ρ>_i（环加 + 数乘公开常数 2^s；SCL_WRAPAROUND
  //    标注在 AdditiveShare 运算内）。
  const std::uint64_t kPow2s = std::uint64_t(1) << s;
  AdditiveShare<Z64, Plain> c_local = in + rho_share.scale(kPow2s);

  // 3) 互发 c_i（在线 1 轮）。通信序：双方对称"先 send 后 recv"（代码路径
  //    一致；SimChannel 队列无界、TcpChannel socket 双缓冲，均无交叉死锁）。
  IChannel& ch = party.channel();
  ch.send(to_bytes(c_local.data(), n));
  // 第二次 Result 解包不走 SCL_TRY：宏展开的 scl_try_result_ 与上方第一次
  // 使用同名（-Wshadow 下嵌套块也报错），手动解包（模式与 SCL_TRY 一致：
  // is_err -> return err 透传，§5.1）。
  Result<Buffer> peer_result = ch.recv();
  if (peer_result.is_err()) {
    return Result<AdditiveShare<Z64, Plain>>::err(peer_result.error());
  }
  Buffer peer_buf = std::move(peer_result.value());
  if (peer_buf.size() != n * sizeof(std::uint64_t)) {
    // 错误信息只含公开元数据（长度数字，§4.8）。
    return Result<AdditiveShare<Z64, Plain>>::err(
        {SclErrorCode::kChannelClosed, "trunc_share: peer frame size mismatch"});
  }

  // 4) c = c_0 + c_1 = x + 2^s·ρ（模 2^64，公开值——协议设计，头注安全性注记）。
  std::vector<std::uint64_t> c_pub(n);
  std::memcpy(c_pub.data(), peer_buf.data(), n * sizeof(std::uint64_t));
  for (std::size_t i = 0; i < n; ++i) {
    // SCL_WRAPAROUND: 环加法，有意环绕（依据 development-plan §2.1）。
    c_pub[i] += c_local[i];
  }

  // 5) 输出份额（头注公式；分支仅依赖公开值 c 与公开 party_id——SCL_CT_PUB）：
  //    P0：<y>_0 = ĉ − <ρ>_0；P1：<y>_1 = −<ρ>_1。
  //    逐元素构造为单次填充（无中途临时份额：−<ρ>_i = <ρ>_i·(环 −1)）。
  SecretVec out(n);
  const bool is_p0 = (party.party_id() == 0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t c_shift = arith_shift_public(c_pub[i], s);
    if (is_p0) {
      // SCL_WRAPAROUND: 环减法，有意环绕。
      out[i] = c_shift - rho_share[i];
    } else {
      // SCL_WRAPAROUND: 环取负（0 − x），有意环绕。
      out[i] = 0 - rho_share[i];
    }
  }
  return Result<AdditiveShare<Z64, Plain>>::ok(
      AdditiveShare<Z64, Plain>(std::move(out)));
}

}  // namespace sharea::share
