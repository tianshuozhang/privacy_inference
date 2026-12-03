// runtime/tamper_channel.h —— TamperChannel：IChannel 装饰器（债务 B 任务 2）
// （development-plan.md §7.4 安全性自检——在线通道级注入面；M4-6.5-8 记 debt
//  "在线通道级 hook TamperChannel 装饰器注入" 的收口）
//
// ============ 用途 ============
// adversary 测试的在线协议帧注入：包装任意 IChannel（SimChannel/TcpChannel），
// 按策略在 send 路径篡改帧字节——模拟 deviate-from-protocol 的通道级攻击面
// （恶意方"发送了被篡改的协议帧"）。上层协议（Beaver e/f 一致性校验、
// MAC 链、回发校验轮）对篡改帧的检出能力由此测试面实证。
//
// 策略（TamperPolicy）：
// - kNone：透传（对照组——与裸通道行为逐字节一致）；
// - kFlipFirstByte：帧首字节按位翻转（最小篡改注入）；
// - kFlipByteAt(i)：帧第 i 字节按位翻转（越界静默忽略——策略不产生错误面）；
// - kDropFrame：帧被丢弃（对端 recv 永远等不到——仅用于非阻塞路径测试）。
//
// ============ 计量口径 ============
// bytes_sent/bytes_recv 透传底层通道（§5.5 计量唯一来源纪律——装饰器不做
// 二次统计）；篡改计数 tampered_sends() 独立累计（本装饰器自身的注入审计面，
// 非通信量口径）。
//
// 布局：runtime 层（IChannel 家族，§5.2 职责宪章——不理解协议语义，
// 只做字节面篡改；header-only：纯转发 + 小策略逻辑，无 TU）。
#ifndef SHAREA_RUNTIME_TAMPER_CHANNEL_H_
#define SHAREA_RUNTIME_TAMPER_CHANNEL_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "runtime/channel.h"

namespace sharea {

// 通道篡改策略（adversary 注入面——见头注）。
enum class TamperPolicy : std::uint8_t {
  kNone,           // 透传（对照）
  kFlipFirstByte,  // 帧首字节按位翻转
  kFlipByteAt,     // 帧第 k 字节按位翻转（k 越界静默忽略）
  kDropFrame,      // 丢弃帧（对端阻塞等待——用于拒绝服务面测试）
};

// TamperChannel：IChannel 装饰器——包底层 IChannel，send 路径按策略篡改。
// 线程安全性与底层通道一致（装饰器自身仅 tampered 计数 atomic）。
class TamperChannel final : public IChannel {
 public:
  // kFlipByteAt 策略的字节索引；其余策略忽略。
  explicit TamperChannel(IChannel& inner, TamperPolicy policy,
                        std::size_t byte_at = 0) noexcept
      : m_inner(&inner), m_policy(policy), m_byte_at(byte_at) {}

  TamperChannel(const TamperChannel&) = delete;
  TamperChannel& operator=(const TamperChannel&) = delete;
  ~TamperChannel() override = default;

  void send(const Buffer& buf) override {
    if (m_policy == TamperPolicy::kDropFrame) {
      // 丢弃：不落底层（对端 recv 阻塞——策略语义）。
      m_tampered.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (m_policy == TamperPolicy::kNone) {
      m_inner->send(buf);
      return;
    }
    // 篡改路径：副本上翻转目标字节（不污染调用方 Buffer）。
    Buffer tampered = buf;
    std::size_t idx = (m_policy == TamperPolicy::kFlipFirstByte) ? 0 : m_byte_at;
    if (idx < tampered.size()) {
      tampered[idx] = static_cast<std::uint8_t>(tampered[idx] ^ 0xFF);
      m_tampered.fetch_add(1, std::memory_order_relaxed);
    }
    m_inner->send(tampered);
  }

  Result<Buffer> recv() override { return m_inner->recv(); }
  void flush() override { m_inner->flush(); }

  // 通信量计量：透传底层（唯一来源纪律——见头注计量口径）。
  std::uint64_t bytes_sent() const override { return m_inner->bytes_sent(); }
  std::uint64_t bytes_recv() const override { return m_inner->bytes_recv(); }

  // 注入审计面：被篡改（含丢弃）的 send 次数。
  std::uint64_t tampered_sends() const {
    return m_tampered.load(std::memory_order_relaxed);
  }

  TamperPolicy policy() const noexcept { return m_policy; }

 private:
  IChannel* m_inner;  // 非所有（调用方持有底层通道）
  TamperPolicy m_policy;
  std::size_t m_byte_at;
  std::atomic<std::uint64_t> m_tampered{0};
};

}  // namespace sharea

#endif  // SHAREA_RUNTIME_TAMPER_CHANNEL_H_
