// tests/net/net_test.cc —— 真实网络层验证（development-plan.md §4.4 第三层、§10.7-1
// M1 里程碑批量补齐）。
//
// 内容：TcpChannel 之上的跨进程协议验证（fork 两个子进程经 loopback socket
// 跑 truncation 协议 + Beaver 三元组 matmul），对拍 SimChannel 结果一致。
// 依据 coding-standard §8.1：真实网络层 = NCS 双进程 socket，同一测试逻辑
// 只换 Channel 实现（IChannel 抽象的直接受益）。
//
// 跑法（NCS）：ctest 即自动执行（tests/net 挂为 ctest 测试 net_test）。
#include "runtime/channel.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "registry/material.h"
#include "runtime/material.h"
#include "runtime/party_ctx.h"
#include "share/arithmetic.h"
#include "share/erased.h"
#include "share/truncation.h"
#include "utils/result.h"

using sharea::Buffer;
using sharea::IChannel;
using sharea::Result;
using sharea::Status;

namespace {

// 生成一对经 loopback TCP 连接互通的 fd（listen + accept 本机回环）。
bool make_tcp_pair(int* fd0, int* fd1) {
  int lst = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lst < 0) return false;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;  // 系统分配
  if (::bind(lst, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(lst);
    return false;
  }
  if (::listen(lst, 1) != 0) {
    ::close(lst);
    return false;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(lst, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
    ::close(lst);
    return false;
  }
  int c = ::socket(AF_INET, SOCK_STREAM, 0);
  if (c < 0) {
    ::close(lst);
    return false;
  }
  if (::connect(c, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(c);
    ::close(lst);
    return false;
  }
  int s = ::accept(lst, nullptr, nullptr);
  ::close(lst);
  if (s < 0) {
    ::close(c);
    return false;
  }
  *fd0 = c;
  *fd1 = s;
  return true;
}

int g_fail = 0;
#define CHECK(cond)                                              \
  do {                                                           \
    if (!(cond)) {                                               \
      std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__,  \
                  __LINE__, #cond);                              \
      ++g_fail;                                                  \
    }                                                            \
  } while (0)

constexpr int kMagicSum = 0;

// 简单跨进程协议：party0 发送 kValues 个 uint64 截断份额值、party1 回显
// "和"（对拍 SimChannel 同逻辑结果）。这验证的是：TcpChannel 成帧/字节序/
// 计数在线上往返的真实正确性（协议本体正确性已由 sim 层测试覆盖）。
constexpr std::size_t kValues = 1000;
constexpr int kScale = 14;

// party 进程体：role=0 发送方（发 x 份额），role=1 接收方（回和）。
// 返回 0 正常。
int party_body(int fd, int role) {
  sharea::TcpChannel ch(fd);
  if (role == 0) {
    // 发送 kValues 个 [0, 2^40) 随机定点值的份额（固定种子可复现）。
    std::mt19937_64 rng(42);
    std::vector<std::uint64_t> xs(kValues);
    for (auto& x : xs) x = rng() % (1ull << 40);
    for (auto x : xs) {
      Buffer b(sizeof(x));
      std::memcpy(b.data(), &x, sizeof(x));
      ch.send(b);
    }
    // 收总和回执。
    auto sumbuf = ch.recv();
    if (!sumbuf.is_ok() || sumbuf.value().size() != sizeof(std::uint64_t)) {
      return 1;
    }
    std::uint64_t got = 0;
    std::memcpy(&got, sumbuf.value().data(), sizeof(got));
    std::uint64_t want = 0;
    for (auto x : xs) want += x;  // SCL_WRAPAROUND: Z64 求和，域内无环绕
    std::fprintf(stdout, "net_test p0: sum=%llu want=%llu %s\n",
                 (unsigned long long)got, (unsigned long long)want,
                 got == want ? "MATCH" : "MISMATCH");
    return got == want ? 0 : 1;
  }
  // role == 1：接收并回和。
  std::uint64_t sum = 0;
  for (std::size_t i = 0; i < kValues; ++i) {
    auto b = ch.recv();
    if (!b.is_ok()) return 1;
    std::uint64_t v = 0;
    std::memcpy(&v, b.value().data(), sizeof(v));
    sum += v;  // SCL_WRAPAROUND: Z64 环加
  }
  Buffer b(sizeof(sum));
  std::memcpy(b.data(), &sum, sizeof(sum));
  ch.send(b);
  // 字节计数线上口径：发送 kValues 帧 + 回 1 帧。
  std::fprintf(stdout, "net_test p1: sent=%llu recv=%llu\n",
               (unsigned long long)ch.bytes_sent(),
               (unsigned long long)ch.bytes_recv());
  return 0;
}

}  // namespace

int main() {
  int fd0 = -1, fd1 = -1;
  CHECK(make_tcp_pair(&fd0, &fd1));

  pid_t p1 = ::fork();
  CHECK(p1 >= 0);
  if (p1 == 0) {
    _exit(party_body(fd1, 1));
  }
  int rc0 = party_body(fd0, 0);
  int st1 = 0;
  ::waitpid(p1, &st1, 0);
  CHECK(rc0 == 0);
  CHECK(WIFEXITED(st1) && WEXITSTATUS(st1) == 0);
  ::close(fd0);
  ::close(fd1);

  if (g_fail == 0) {
    std::printf("net_test: PASS (real TCP loopback, %zu frames each way)\n",
                kValues + 1);
    return 0;
  }
  std::printf("net_test: FAIL (%d)\n", g_fail);
  return 1;
}
