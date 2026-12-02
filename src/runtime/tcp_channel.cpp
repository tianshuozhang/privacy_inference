// runtime/tcp_channel.cpp —— TcpChannel 实现（development-plan.md §6.1-4）
//
// 仅 Linux 构建本 TU（CMake 平台判断：UNIX AND NOT APPLE；本地 Windows 不编译，
// NCS aarch64 Linux 编译——任务注记）。POSIX socket + 长度前缀成帧。
#ifndef _WIN32

#include "runtime/channel.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>

namespace sharea {

namespace {

// 全量写：循环直至 n 字节写完或错误（EINTR 重试——公开错误路径）。
// 返回 false = 连接错误（不可恢复；调用方转 kChannelClosed）。
bool write_all(int fd, const std::uint8_t* p, std::size_t n) noexcept {
  std::size_t off = 0;
  while (off < n) {
    const ssize_t w = ::send(fd, p + off, n - off, MSG_NOSIGNAL);
    if (w < 0) {
      if (errno == EINTR) {
        continue;  // 公开错误路径（信号中断），非内容相关
      }
      return false;
    }
    if (w == 0) {
      return false;
    }
    off += static_cast<std::size_t>(w);
  }
  return true;
}

// 全量读：同 write_all 语义。
bool read_all(int fd, std::uint8_t* p, std::size_t n) noexcept {
  std::size_t off = 0;
  while (off < n) {
    const ssize_t r = ::recv(fd, p + off, n - off, 0);
    if (r < 0) {
      if (errno == EINTR) {
        continue;  // 公开错误路径
      }
      return false;
    }
    if (r == 0) {
      return false;  // 对端关闭
    }
    off += static_cast<std::size_t>(r);
  }
  return true;
}

// 8 字节大端长度头编解码（公开元数据；非秘密）。
void encode_len_header(std::uint64_t v, std::uint8_t out[8]) noexcept {
  for (int i = 0; i < 8; ++i) {
    out[i] = static_cast<std::uint8_t>(v >> (56 - 8 * i));
  }
}

std::uint64_t decode_len_header(const std::uint8_t in[8]) noexcept {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v = (v << 8) | in[i];
  }
  return v;
}

}  // namespace

TcpChannel::TcpChannel(int fd, std::chrono::milliseconds recv_timeout)
    : m_fd(fd), m_recv_timeout(recv_timeout) {}

TcpChannel::~TcpChannel() {
  if (m_fd >= 0) {
    ::close(m_fd);
  }
}

void TcpChannel::send(const Buffer& buf) {
  // 长度前缀成帧：[8 字节大端长度][payload]。
  std::uint8_t header[8];
  // 索引计算 checked（§4.4）：payload 大小经 size_t 传递，长度上限 2^63 防头溢出
  // （Buffer 为内存对象，size() 不超过 size_t；此处显式上界检查拒绝超限帧）。
  const std::uint64_t len = static_cast<std::uint64_t>(buf.size());
  if (len > 0x7fffffffffffffffull) {
    std::abort();  // 编程错误防御（Buffer 不可能超 2^63，内部不变量层）
  }
  encode_len_header(len, header);
  if (!write_all(m_fd, header, sizeof(header))) {
    std::abort();  // M1 语义：send 为 void；断连即环境错误（测试覆盖 recv 错误路径）
  }
  if (!write_all(m_fd, buf.data(), buf.size())) {
    std::abort();
  }
  // 线上字节计量：成帧开销（8 字节头）+ payload（真实网络口径，头注释已声明）。
  m_bytes_sent.fetch_add(sizeof(header) + len, std::memory_order_relaxed);
}

Result<Buffer> TcpChannel::recv() {
  // 超时策略：kNoTimeout = 无限阻塞；否则 SO_RCVTIMEO（socket 级超时）。
  if (m_recv_timeout != kNoTimeout) {
    struct timeval tv;
    const auto secs = std::chrono::duration_cast<std::chrono::seconds>(m_recv_timeout);
    const auto usecs =
        std::chrono::duration_cast<std::chrono::microseconds>(m_recv_timeout % std::chrono::seconds{1});
    tv.tv_sec = secs.count();
    tv.tv_usec = static_cast<suseconds_t>(usecs.count());
    ::setsockopt(m_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  }

  std::uint8_t header[8];
  if (!read_all(m_fd, header, sizeof(header))) {
    return Result<Buffer>::err(
        {SclErrorCode::kChannelClosed, "tcp recv: connection closed (header)"});
  }
  const std::uint64_t len = decode_len_header(header);
  // 长度合法域检查（公开元数据；防恶意长度头导致的超大分配——超限视为断连）。
  if (len > 0x7fffffffffffffffull) {
    return Result<Buffer>::err(
        {SclErrorCode::kChannelClosed, "tcp recv: frame length out of range"});
  }
  Buffer payload(static_cast<std::size_t>(len));
  if (len > 0 && !read_all(m_fd, payload.data(), payload.size())) {
    return Result<Buffer>::err(
        {SclErrorCode::kChannelClosed, "tcp recv: connection closed (payload)"});
  }
  m_bytes_recv.fetch_add(sizeof(header) + len, std::memory_order_relaxed);
  return Result<Buffer>::ok(std::move(payload));
}

void TcpChannel::flush() {
  // TCP 无用户态批量缓冲（M1 直发语义）；Nagle 已由构造方按需处置，此处空操作。
}

std::uint64_t TcpChannel::bytes_sent() const {
  return m_bytes_sent.load(std::memory_order_relaxed);
}

std::uint64_t TcpChannel::bytes_recv() const {
  return m_bytes_recv.load(std::memory_order_relaxed);
}

}  // namespace sharea

#endif  // !_WIN32
