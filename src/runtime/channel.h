// runtime/channel.h —— 通信通道抽象（development-plan.md §5.3 机制四、§6.1-4）
//
// 职责宪章（§5.2）：runtime 负责角色、通信、物料池、两阶段调度——不做密码学、
// 不理解物料语义。Channel 抽象是部署形态可替换的落点：仿真内存通道
// （SimChannel）与真实网络（TcpChannel）共用全部上层代码（正确性三层验证
// §4.4 的直接受益方：仿真器与真实网络只换 Channel 实现）。
//
// 通信量计量（§5.5）：微基准通信量指标唯一来源 = IChannel::bytes_sent()/
// bytes_recv()（任何 kernel 不得自行统计）；计数器 std::atomic<uint64_t>，
// relaxed 序（coding-standard §6.2：统计量无顺序依赖）。
//
// 接口签名（主文档 §5.3 机制四冻结）：send/recv/flush/bytes_sent/bytes_recv。
// Buffer 载体为 std::vector<uint8_t>（传输态字节序列；驻留秘密的存储纪律
// §4.2 由协议层 SecretVec/MaterialHandle 承担，序列化边界即所有权转移边界）。
//
// 通道内容与 CT（§4.1）：SimChannel 传输秘密字节，但管道本身不分支于内容
// （队列入出队仅依赖长度/指针，公开元数据）——runtime 无 CT 函数，
// 不登记 ct-inventory.md。
#ifndef SHAREA_RUNTIME_CHANNEL_H_
#define SHAREA_RUNTIME_CHANNEL_H_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "utils/result.h"

namespace sharea {

// 通信缓冲（字节序列；成帧/解帧由 Channel 实现负责）。
using Buffer = std::vector<std::uint8_t>;

// 通道抽象（development-plan.md §5.3 机制四）。
//
// M1 语义：
// - send：聚合批量发送（一次一帧；批内聚合由调用方拼 Buffer）；
// - recv：阻塞接收下一帧（返回完整帧）；超时策略由实现构造时配置
//   （默认无限等待；超时返回 Result err kChannelClosed）；
// - flush：批量落网（M2 流水线前为空实现/直发语义）；
// - bytes_sent/bytes_recv：通信量计量唯一来源（§5.5）。
class IChannel {
 public:
  virtual ~IChannel() = default;

  virtual void send(const Buffer& buf) = 0;
  virtual Result<Buffer> recv() = 0;
  virtual void flush() = 0;
  virtual std::uint64_t bytes_sent() const = 0;
  virtual std::uint64_t bytes_recv() const = 0;
};

// ---- SimChannel：内存仿真通道 ----
//
// 一对 endpoint 经共享队列互通（单进程协议仿真器，§4.4 第二层）。
// 构造：make_sim_channel_pair() 返回一对（所有权归调用方，unique_ptr）。
// recv 阻塞直至对端帧到达（线程安全；仿真器每方独立线程场景）。
//
// 字节计数：双向独立计数；每帧计 payload 字节数（内存队列无成帧开销——
// 序列化字节数即 payload 字节数；PBT 属性在 tests/runtime_test.cc 体现）。
class SimChannel final : public IChannel {
 public:
  ~SimChannel() override;

  SimChannel(const SimChannel&) = delete;
  SimChannel& operator=(const SimChannel&) = delete;

  void send(const Buffer& buf) override;
  // 阻塞接收（M1 默认无限等待；内存仿真无超时路径——超时策略属 TcpChannel）。
  Result<Buffer> recv() override;
  void flush() override;  // 内存通道：无网络缓冲，空操作
  std::uint64_t bytes_sent() const override;
  std::uint64_t bytes_recv() const override;

 private:
  friend std::pair<std::unique_ptr<SimChannel>, std::unique_ptr<SimChannel>>
  make_sim_channel_pair();
  struct SimShared;

  explicit SimChannel(SimShared* shared, bool is_first_end);

  // 共享态（对端持有同一 SimShared；引用计数析构，末端释放）。
  SimShared* m_shared;
  // 本端方向标记：first end 的出队队列 = A->B 队列。
  bool m_first_end;
  // 本端发送计数（对端接收计数在 SimShared 内维护，recv 时累加到本端
  // bytes_recv 视图——见实现注记）。
  std::atomic<std::uint64_t> m_bytes_sent;
  std::atomic<std::uint64_t> m_bytes_recv;
};

// 构造一对互通的 SimChannel（双方各持一端；帧 FIFO 送达）。
// 返回的两端：first 的 send -> second 的 recv；second 的 send -> first 的 recv。
std::pair<std::unique_ptr<SimChannel>, std::unique_ptr<SimChannel>>
make_sim_channel_pair();

// ---- TcpChannel：真实网络通道（仅 Linux 构建该 TU）----
//
// POSIX socket 实现（NCS Linux 部署用；本地 Windows 不编译 tcp_channel.cpp——
// CMake 平台判断仅 Linux 构建，报告注明）。长度前缀成帧（8 字节大端长度头 +
// payload）；超时策略构造时可配（默认无限等待）。
//
// 字节计数：sent = 长度头 + payload（线上实际字节——真实网络计量含成帧开销，
// 与 SimChannel（无成帧）口径差异如实记录：微基准跨实现对比时以线上字节为准）。
class TcpChannel final : public IChannel {
 public:
  // 超时策略：recv 阻塞上限；kNoTimeout = 无限等待（默认）。
  static constexpr std::chrono::milliseconds kNoTimeout{-1};

  // fd 归通道所有（析构关闭）；timeout 作用于 recv 的等待阶段。
  explicit TcpChannel(int fd,
                      std::chrono::milliseconds recv_timeout = kNoTimeout);
  ~TcpChannel() override;

  TcpChannel(const TcpChannel&) = delete;
  TcpChannel& operator=(const TcpChannel&) = delete;

  void send(const Buffer& buf) override;
  // 超时策略：超时返回 err kChannelClosed（socket 同步语义下超时即断连处理）。
  Result<Buffer> recv() override;
  void flush() override;  // TCP 无用户态缓冲聚合：直发语义（M2 前无批量缓冲）
  std::uint64_t bytes_sent() const override;
  std::uint64_t bytes_recv() const override;

 private:
  int m_fd;
  std::chrono::milliseconds m_recv_timeout;
  std::atomic<std::uint64_t> m_bytes_sent;
  std::atomic<std::uint64_t> m_bytes_recv;
};

}  // namespace sharea

#endif  // SHAREA_RUNTIME_CHANNEL_H_
