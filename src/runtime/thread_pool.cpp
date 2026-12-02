// runtime/thread_pool.cpp —— 库唯一线程池实现（development-plan.md §6.1-4）
//
// 结构：固定 worker 数；par_for 把 [0,n) 分成若干块（块边界对齐缓存行粒度，
// §6.3）压入任务队列，worker 抢占执行，调用线程等待全部块完成（pending
// 计数归零）——调用线程同步语义（主文档 §5.5：par_for 返回即完成）。
//
// 每 worker 独立 Prg：槽位与线程一一固定映射（构造时分配），流经
// derive_child(kPrgDomainWorker, worker_index) 域分片隔离（coding-standard
// §6.1：禁止共享 CTR 状态；域值常量为 runtime 内部约定——池内隔离由
// (domain, index) 保证，跨池隔离由各池独立 OS 种子保证）。
//
// 对齐说明：块边界按 uint64_t 元素数对齐到 kCachelineSize/8 的整数倍
// （块间无共享缓存行——SCL 数据元素即 uint64_t 环元素，主文档 §2.1）；
// PRG 槽位数组经 aligned new 按 kCachelineSize 对齐（std::vector 不保证
// 元素级 > max_align_t 对齐，§6.3）。
#include "runtime/thread_pool.h"

#include <cassert>
#include <condition_variable>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace sharea {

namespace {

// 缓存行粒度（uint64_t 元素数）：块边界必须是该值整数倍（块边界对齐缓存行）。
constexpr std::size_t kBlockGranuleElems =
    kCachelineSize / sizeof(std::uint64_t) > 0 ? kCachelineSize / sizeof(std::uint64_t)
                                               : 1;

// worker Prg 派生域（内部约定，见文件头注释）。
constexpr std::uint32_t kPrgDomainWorker = 0x52544E50;  // "RTNP"

}  // namespace

// 一次性块任务。
struct ThreadPool::Task {
  ParForFn fn = nullptr;
  void* ctx = nullptr;
  std::size_t begin = 0;
  std::size_t end = 0;
};

// 任务队列 + 同步态（mutex + condvar；不引第三方）。
struct ThreadPool::PoolState {
  std::mutex mtx;
  std::condition_variable cv_work;  // worker 等任务到达/关停
  std::condition_variable cv_done;  // par_for 调用线程等全部块完成
  std::vector<Task> tasks;          // 环形队列存储（[head,tail) 有效，模 cap）
  std::size_t head = 0;
  std::size_t tail = 0;
  std::size_t pending = 0;  // 未完成块数（队列中 + 执行中）
  bool busy = false;        // par_for 进行中（队列缓冲由当前调用线程拥有）
  bool shutdown = false;
};

// PRG 槽位（每 worker 一个独立 Prg；alignas 伪共享隔离，§6.3）。
struct alignas(kCachelineSize) ThreadPool::WorkerSlot {
  sharea::crypto::prg::Prg prg;
};

// aligned new 管理的槽位数组（WorkerSlot 含非平凡 Prg，逐个构造/析构）。
struct ThreadPool::SlotArray {
  WorkerSlot* slots = nullptr;
  std::size_t count = 0;

  explicit SlotArray(std::size_t n) : count(n) {
    if (n == 0) {
      return;
    }
    void* raw = ::operator new[](sizeof(WorkerSlot) * n, std::align_val_t{kCachelineSize});
    auto* p = static_cast<WorkerSlot*>(raw);
    for (std::size_t i = 0; i < n; ++i) {
      // OS 种子构造后立即按 (域, 索引) 重派生：OS 种子只作父种子。
      new (&p[i]) WorkerSlot{};
      p[i].prg = p[i].prg.derive_child(kPrgDomainWorker, i);
    }
    slots = p;
  }

  ~SlotArray() {
    if (slots == nullptr) {
      return;
    }
    for (std::size_t i = 0; i < count; ++i) {
      slots[i].~WorkerSlot();
    }
    ::operator delete[](slots, std::align_val_t{kCachelineSize});
  }

  SlotArray(const SlotArray&) = delete;
  SlotArray& operator=(const SlotArray&) = delete;
};

ThreadPool::ThreadPool(std::size_t num_threads) {
  const std::size_t n = (num_threads == 0) ? 1 : num_threads;

  m_state = new PoolState{};
  m_slots = new SlotArray(n);

  // 任务队列容量：每 par_for 最多 n 块（分块策略 ≤ worker 数，见 par_for）；
  // 容量 n+1 哨兵留余量（环形队列 head==tail 表示空）。
  m_state->tasks.resize(n + 1);

  m_workers.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    m_workers.emplace_back([this, i] { worker_loop(i); });
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(m_state->mtx);
    m_state->shutdown = true;
  }
  m_state->cv_work.notify_all();
  for (auto& w : m_workers) {
    w.join();  // 析构 join（不 detach）
  }
  delete m_slots;
  delete m_state;
}

std::size_t ThreadPool::num_threads() const noexcept { return m_workers.size(); }

void ThreadPool::par_for(std::size_t n, ParForFn f, void* ctx) {
  if (n == 0) {
    return;
  }
  assert(f != nullptr && "par_for: fn is null");
  if (f == nullptr) {
    return;
  }

  const std::size_t workers = m_workers.size();
  const std::size_t cap = m_state->tasks.size();

  // 分块（块边界对齐缓存行粒度，§6.3）：
  // - 块数 = min(workers, ceil(n / 粒度))——块数不超过 worker 数（简单队列
  //   容量模型）；也不把块切得比缓存行粒度还细（对齐无意义化）；
  // - 每块大小 = align_up(ceil(n / 块数))：块边界（除尾块）对齐粒度整数倍。
  std::size_t n_blocks = workers;
  const std::size_t max_useful_blocks = (n + kBlockGranuleElems - 1) / kBlockGranuleElems;
  if (n_blocks > max_useful_blocks) {
    n_blocks = max_useful_blocks;
  }
  if (n_blocks == 0) {
    n_blocks = 1;
  }
  std::size_t block = (n + n_blocks - 1) / n_blocks;
  block = ((block + kBlockGranuleElems - 1) / kBlockGranuleElems) * kBlockGranuleElems;

  // 填充环形队列（busy 期间队列缓冲归调用线程；worker 只在锁内读 [head,tail)）。
  {
    std::size_t begin = 0;
    std::size_t queued = 0;
    {
      std::lock_guard<std::mutex> lock(m_state->mtx);
      assert(!m_state->busy && "par_for: concurrent par_for on one pool is unsupported (M1)");
      m_state->busy = true;
      m_state->head = 0;
      m_state->tail = 0;
      m_state->pending = 0;

      while (begin < n) {
        std::size_t end = begin + block;
        if (end > n) {
          end = n;  // 尾块：剩余全量（可小于粒度——尾部无相邻写者）
        }
        Task t;
        t.fn = f;
        t.ctx = ctx;
        t.begin = begin;
        t.end = end;
        m_state->tasks[m_state->tail] = t;
        m_state->tail = (m_state->tail + 1) % cap;
        ++m_state->pending;
        begin = end;
        ++queued;
        (void)queued;
      }
    }
    m_state->cv_work.notify_all();

    // 等待全部块完成（调用线程同步语义）。
    {
      std::unique_lock<std::mutex> lock(m_state->mtx);
      m_state->cv_done.wait(lock, [this] { return m_state->pending == 0; });
      m_state->busy = false;
      m_state->head = 0;
      m_state->tail = 0;
    }
  }
}

void ThreadPool::worker_loop(std::size_t worker_index) {
  PoolState& st = *m_state;
  WorkerSlot& slot = m_slots->slots[worker_index];
  const std::size_t cap = st.tasks.size();
  for (;;) {
    Task t;
    {
      std::unique_lock<std::mutex> lock(st.mtx);
      st.cv_work.wait(lock, [&st] { return st.shutdown || st.head != st.tail; });
      if (st.shutdown && st.head == st.tail) {
        return;
      }
      t = st.tasks[st.head];
      st.head = (st.head + 1) % cap;
    }
    t.fn(t.ctx, t.begin, t.end, slot.prg);
    bool last = false;
    {
      std::lock_guard<std::mutex> lock(st.mtx);
      last = (--st.pending == 0);
    }
    if (last) {
      st.cv_done.notify_one();
    }
  }
}

}  // namespace sharea
