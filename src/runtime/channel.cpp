// runtime/channel.cpp —— SimChannel 实现（development-plan.md §6.1-4）
//
// 内存仿真通道：一对 endpoint 共享两个 FIFO 队列（mutex + condvar，不引第三方）。
// TcpChannel 的实现在 tcp_channel.cpp（仅 Linux 构建，CMake 平台判断）。
#include "runtime/channel.h"

#include <memory>

namespace sharea {

// 每方向一个 FIFO 队列：侵入式单链表 + condvar（队列入出队仅依赖指针与长度，
// 不分支于内容——channel 管道非 CT 对象，§4.1 不适用，头部注释已声明）。
struct SimChannel::SimShared {
  struct Frame {
    Buffer data;
    Frame* next = nullptr;
  };

  // 方向队列：head 出队端、tail 入队端（FIFO）。
  struct Direction {
    std::mutex mtx;
    std::condition_variable cv;
    Frame* head = nullptr;
    Frame* tail = nullptr;
  };

  // A->B 与 B->A 两个方向；两端各自按方向标记使用。
  Direction dir_ab;
  Direction dir_ba;

  // 引用计数：两端析构各 -1，归零释放队列残留帧。
  std::mutex ref_mtx;
  int refcount = 2;
};

SimChannel::SimChannel(SimShared* shared, bool is_first_end)
    : m_shared(shared), m_first_end(is_first_end) {}

SimChannel::~SimChannel() {
  bool last = false;
  {
    std::lock_guard<std::mutex> lock(m_shared->ref_mtx);
    --m_shared->refcount;
    last = (m_shared->refcount == 0);
  }
  if (last) {
    // 残留帧（对端未 recv 的帧）清空（帧内容可能含协议字节——简单清空即可，
    // Buffer 是传输态载体，非驻留秘密容器，头部注释已声明存储纪律归属）。
    auto drain = [](SimShared::Direction& d) {
      while (d.head != nullptr) {
        SimShared::Frame* f = d.head;
        d.head = f->next;
        delete f;
      }
      d.tail = nullptr;
    };
    drain(m_shared->dir_ab);
    drain(m_shared->dir_ba);
    delete m_shared;
  }
}

void SimChannel::send(const Buffer& buf) {
  auto* frame = new SimShared::Frame{};
  frame->data = buf;  // 拷贝入队（接收方获得独立副本；M1 语义清晰优先）
  // 本端 -> 对端方向：first end 发往 A->B 队列（second 端从其 recv）。
  SimShared::Direction& out = m_first_end ? m_shared->dir_ab : m_shared->dir_ba;
  {
    std::lock_guard<std::mutex> lock(out.mtx);
    if (out.tail == nullptr) {
      out.head = frame;
      out.tail = frame;
    } else {
      out.tail->next = frame;
      out.tail = frame;
    }
  }
  out.cv.notify_one();
  m_bytes_sent.fetch_add(buf.size(), std::memory_order_relaxed);
}

Result<Buffer> SimChannel::recv() {
  // 本端 recv 队列 = 对端发来方向：first end 从 B->A 队列收。
  SimShared::Direction& in = m_first_end ? m_shared->dir_ba : m_shared->dir_ab;
  SimShared::Frame* frame = nullptr;
  {
    std::unique_lock<std::mutex> lock(in.mtx);
    in.cv.wait(lock, [&in] { return in.head != nullptr; });
    frame = in.head;
    in.head = frame->next;
    if (in.head == nullptr) {
      in.tail = nullptr;
    }
  }
  Buffer out = std::move(frame->data);
  delete frame;
  m_bytes_recv.fetch_add(out.size(), std::memory_order_relaxed);
  return Result<Buffer>::ok(std::move(out));
}

void SimChannel::flush() {
  // 内存通道无网络缓冲：空操作（M1 语义；M2 批量落网仅 TcpChannel 相关）。
}

std::uint64_t SimChannel::bytes_sent() const {
  return m_bytes_sent.load(std::memory_order_relaxed);
}

std::uint64_t SimChannel::bytes_recv() const {
  return m_bytes_recv.load(std::memory_order_relaxed);
}

std::pair<std::unique_ptr<SimChannel>, std::unique_ptr<SimChannel>>
make_sim_channel_pair() {
  auto* shared = new SimChannel::SimShared{};
  // 引用计数初值 2 在 SimShared 定义处；两端各自持一 End。
  auto first = std::unique_ptr<SimChannel>(new SimChannel(shared, true));
  auto second = std::unique_ptr<SimChannel>(new SimChannel(shared, false));
  return {std::move(first), std::move(second)};
}

}  // namespace sharea
