// runtime/thread_pool.h —— 库唯一线程池（development-plan.md §5.5 线程模型、
// §6.1-4；coding-standard.md §6.1、§6.3）
//
// 职责宪章（§5.2）：runtime 不做密码学、不理解物料语义；本组件是全库
// **唯一**线程池（coding-standard §6.1：kernel 禁自建线程——crypto/ops 内
// std::thread/std::async 由 tools/check-threads.sh 禁止；并行 for 一律经
// 本池的 par_for 封装）。
//
// 设计要点：
// - 固定 worker 数（构造定死，无动态扩缩——M1/M2 线程模型不需要）；
// - 任务队列：mutex + condvar（不引第三方）；
// - par_for(n, f, ctx)：分块并行，块边界对齐缓存行（§6.3：多线程写相邻
//   元素段必须对齐分块；对齐单位 sharea::kCachelineSize，aarch64 取 128）；
// - 每 worker 独立 Prg（derive_child 域分片；禁止共享 CTR 状态，§6.1）；
// - 析构 join（不 detach）。
//
// 随机性说明：worker 的随机性来自 crypto/prg 的 Prg（runtime 依赖 crypto/prg
// 是主文档 §5.1 分层图明确允许的向下依赖——"runtime 依赖 crypto/prg（仅基础件）
// + registry"）；任务 f 可经 worker_prg 参数取本 worker 的独立 Prg。
#ifndef SHAREA_RUNTIME_THREAD_POOL_H_
#define SHAREA_RUNTIME_THREAD_POOL_H_

#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "crypto/prg/prg.h"

namespace sharea {

// 缓存行大小（伪共享对齐单位，coding-standard §6.3）：
// aarch64（含 Apple Silicon）128 字节伪共享粒度；x86 64。按平台取值。
#if defined(__aarch64__) || defined(__ARM_ARCH)
inline constexpr std::size_t kCachelineSize = 128;
#else
inline constexpr std::size_t kCachelineSize = 64;
#endif

// 并行任务体：参数 (ctx, begin, end, worker_prg)——[begin,end) 半开区间；
// worker_prg 为执行线程的独立 Prg（域分片，流不重叠）。
using ParForFn = void (*)(void* ctx, std::size_t begin, std::size_t end,
                          sharea::crypto::prg::Prg& worker_prg);

// 库唯一线程池（coding-standard §6.1）。
class ThreadPool {
 public:
  // num_threads == 0 退化为 1（防御；显式 0 无意义）。
  explicit ThreadPool(std::size_t num_threads);
  ~ThreadPool();  // 关停队列 + join 全部 worker（不 detach）

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ThreadPool(ThreadPool&&) = delete;
  ThreadPool& operator=(ThreadPool&&) = delete;

  // 固定 worker 数（含全部执行线程；调用线程本身不参与执行——简单同步模型，
  // 调用线程只等待）。
  std::size_t num_threads() const noexcept;

  // 分块并行 for：对 [0, n) 分块，每块 [begin, end) 由一个 worker 调
  // f(ctx, begin, end, worker_prg)。块边界对齐 kCachelineSize（按
  // uint64_t 元素粒度换算，实现见 .cpp）。阻塞直至全部块完成（调用线程
  // 同步语义，主文档 §5.5）。n == 0：无操作直接返回。
  void par_for(std::size_t n, ParForFn f, void* ctx = nullptr);

 private:
  // 内部结构（.cpp 内定义：Task/PoolState/SlotArray/WorkerSlot——
  // Pimpl 式，头文件不暴露同步原语与 PRG 槽布局）。
  struct Task;
  struct PoolState;
  struct WorkerSlot;
  struct SlotArray;

  void worker_loop(std::size_t worker_index);

  PoolState* m_state = nullptr;    // 所有权归本对象（析构 delete）
  SlotArray* m_slots = nullptr;    // aligned PRG 槽数组
  std::vector<std::thread> m_workers;
};

}  // namespace sharea

#endif  // SHAREA_RUNTIME_THREAD_POOL_H_
