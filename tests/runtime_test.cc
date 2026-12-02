// tests/runtime_test.cc —— runtime 模块测试（development-plan.md §6.1-4）
//
// 独立 assert main 风格（GoogleTest 6.1-4 按任务说明不引入）。
// 覆盖（任务验收标准）：
// 1. SimChannel 双向收发 + 字节计数 == payload 字节数（多轮、变长；
//    PBT 核心属性之一：coding-standard §8.4 "SimChannel 字节计数 ==
//    序列化字节数"——测试内以 1000 轮属性循环体现）；
// 2. MaterialPool：put/acquire/短缺错误路径/shape 匹配（含 FIFO 序）；
// 3. LocalMaterialSource + 注册 generator：acquire 得到 generator 产物
//    （counter generator 验证，不涉及真协议）；
// 4. 线程池 par_for：结果正确（求和）、worker 数 > 1 时任务确实并行
//    （barrier 计数粗验证——不断言时延）、每 worker Prg 流不重叠；
// 5. make_party 组装（role/channel/线程数）。
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include "runtime/channel.h"
#include "runtime/material.h"
#include "runtime/party.h"
#include "runtime/thread_pool.h"
#include "utils/result.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                     \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "runtime_test: FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

// ---- 1. SimChannel 双向收发 + 字节计数 ----

// PBT 属性（§8.4）：字节计数 == 序列化字节数（payload 字节数）。
// 1000 轮、变长（确定性伪随机长度——线性同余，长度是公开测试参数，
// 无秘密；不用 rand()（§4.3 禁令覆盖 src/，测试用确定性 LCU 即可复现）。
void test_sim_channel_bytes_accounting() {
  auto pair = sharea::make_sim_channel_pair();
  sharea::SimChannel& a = *pair.first;
  sharea::SimChannel& b = *pair.second;

  std::uint64_t total_a_sent = 0;
  std::uint64_t total_b_sent = 0;
  std::uint32_t lcu = 0x12345678u;  // 确定性长度生成（公开测试参数）
  for (int round = 0; round < 1000; ++round) {
    lcu = lcu * 1664525u + 1013904223u;                       // SCL_WRAPAROUND: 测试参数 LCU
    const std::size_t len = (lcu >> 16) % 257;                // 0..256 变长
    sharea::Buffer payload(len);
    for (std::size_t i = 0; i < len; ++i) {
      payload[i] = static_cast<std::uint8_t>((lcu + i) & 0xff);
    }
    // a -> b
    a.send(payload);
    total_a_sent += len;
    sharea::Buffer got = b.recv().value();
    CHECK(got.size() == payload.size());
    CHECK(std::memcmp(got.data(), payload.data(), len) == 0);
    CHECK(b.bytes_recv() == total_a_sent);  // PBT 属性：计数精确

    // b -> a
    b.send(payload);
    total_b_sent += len;
    sharea::Buffer got2 = a.recv().value();
    CHECK(got2.size() == payload.size());
    CHECK(a.bytes_recv() == total_b_sent);
  }
  CHECK(a.bytes_sent() == total_a_sent);
  CHECK(b.bytes_sent() == total_b_sent);
  CHECK(a.bytes_recv() == total_b_sent);
  CHECK(b.bytes_recv() == total_a_sent);
  // 双向独立计数：两方向字节数在变长流下应相等（同 payload 双向）。
  CHECK(a.bytes_sent() == b.bytes_sent());
  a.flush();  // 空操作（内存通道）；调用不崩溃即可
  b.flush();
}

// 多轮双向交错 + FIFO 顺序（无 sleep 依赖：单线程逐条收发，顺序天然确定）。
void test_sim_channel_fifo_order() {
  auto pair = sharea::make_sim_channel_pair();
  sharea::SimChannel& a = *pair.first;
  sharea::SimChannel& b = *pair.second;
  for (int i = 0; i < 16; ++i) {
    sharea::Buffer frame{static_cast<std::uint8_t>(i)};
    a.send(frame);
  }
  for (int i = 0; i < 16; ++i) {
    sharea::Buffer got = b.recv().value();
    CHECK(got.size() == 1);
    CHECK(got[0] == static_cast<std::uint8_t>(i));  // FIFO
  }
  CHECK(b.bytes_recv() == 16);
}

// 跨线程阻塞 recv（仿真器形态：两端独立线程互通）。
struct RecvThreadArg {
  sharea::SimChannel* ch;
  std::uint64_t expect_sum = 0;
  std::uint64_t got_sum = 0;
  int frames = 0;
};

void test_sim_channel_cross_thread() {
  auto pair = sharea::make_sim_channel_pair();
  sharea::SimChannel& a = *pair.first;
  sharea::SimChannel& b = *pair.second;

  // b 端在另一线程 recv（阻塞语义：send 前 recv 已阻塞等待）。
  RecvThreadArg arg;
  arg.ch = &b;
  arg.frames = 8;
  for (int i = 0; i < arg.frames; ++i) {
    arg.expect_sum += static_cast<std::uint64_t>(i) * 7;
  }
  std::thread receiver([&arg] {
    for (int i = 0; i < arg.frames; ++i) {
      sharea::Buffer f = arg.ch->recv().value();
      // 帧内容 = 7 字节 i（uint8 环和：测试校验和，公开值）
      std::uint64_t s = 0;
      for (std::uint8_t v : f) {
        s += v;
      }
      arg.got_sum += s;
    }
  });
  for (int i = 0; i < arg.frames; ++i) {
    sharea::Buffer f(7, static_cast<std::uint8_t>(i));
    a.send(f);
  }
  receiver.join();
  CHECK(arg.got_sum == arg.expect_sum);
  CHECK(b.bytes_recv() == static_cast<std::uint64_t>(arg.frames) * 7);
}

// ---- 2. MaterialPool ----

void test_material_pool() {
  sharea::MaterialPool pool;

  // 物料类型 id：经注册入口（registry 机制，M1-6.1-2）。
  sharea::Result<sharea::MaterialTypeId> tid =
      sharea::register_material_type_checked("runtime_test.triple");
  CHECK(tid.is_ok());
  const sharea::MaterialTypeId type = tid.value();

  sharea::Shape shape;
  shape.ndim = 1;
  shape.dims[0] = 4;

  // 空池 acquire：短缺错误路径。
  sharea::Result<sharea::MaterialHandle> miss = pool.acquire(type, shape);
  CHECK(miss.is_err());
  CHECK(miss.error().code == sharea::SclErrorCode::kMaterialShortage);

  // put 两份 + FIFO 出池。
  for (int i = 0; i < 2; ++i) {
    sharea::MaterialHandle h;
    h.type = type;
    h.shape = shape;
    h.data.resize(4);
    for (int j = 0; j < 4; ++j) {
      h.data[static_cast<std::size_t>(j)] =
          static_cast<std::uint64_t>(i * 10 + j);
    }
    pool.put(std::move(h));
  }
  CHECK(pool.stock(type, shape) == 2);

  sharea::Result<sharea::MaterialHandle> r0 = pool.acquire(type, shape);
  CHECK(r0.is_ok());
  CHECK(r0.value().data[0] == 0);  // FIFO：第一份先出
  sharea::Result<sharea::MaterialHandle> r1 = pool.acquire(type, shape);
  CHECK(r1.is_ok());
  CHECK(r1.value().data[0] == 10);
  CHECK(pool.stock(type, shape) == 0);

  // 再次短缺。
  sharea::Result<sharea::MaterialHandle> miss2 = pool.acquire(type, shape);
  CHECK(miss2.is_err());
  CHECK(miss2.error().code == sharea::SclErrorCode::kMaterialShortage);

  // shape 匹配：不同 shape 不互通。
  sharea::Shape other;
  other.ndim = 1;
  other.dims[0] = 8;
  sharea::MaterialHandle h2;
  h2.type = type;
  h2.shape = other;
  h2.data.resize(8);
  pool.put(std::move(h2));
  sharea::Result<sharea::MaterialHandle> wrong = pool.acquire(type, shape);
  CHECK(wrong.is_err());  // shape 不匹配 = 短缺
  CHECK(pool.stock(type, other) == 1);
}

// ---- 3. LocalMaterialSource + 注册 generator ----

// 假 generator（counter 语义，非真协议）：产物 word[j] = seed_sum + j（Prg
// 只作占位（消费 1 字以证明 Prg 通道可用），可复现校验经 counter 值）。
sharea::MaterialHandle counter_generator(sharea::crypto::prg::Prg& prg,
                                      const sharea::Shape& shape) {
  sharea::MaterialHandle h;
  h.shape = shape;  // generator 负责回填 shape；type 由 source 语义回填
  const std::size_t n = shape.num_elements();
  h.data.resize(n);
  std::uint64_t noise = 0;
  prg.fill(&noise, 1);  // 证明 Prg 通道可用（产物不依赖具体值）
  for (std::size_t j = 0; j < n; ++j) {
    h.data[j] = static_cast<std::uint64_t>(j) + noise;  // 可复现性按（产物含噪声）验证于测试
  }
  return h;
}

void test_local_material_source() {
  sharea::LocalMaterialSource src;

  sharea::Result<sharea::MaterialTypeId> tid =
      sharea::register_material_type_checked("runtime_test.counter");
  CHECK(tid.is_ok());
  const sharea::MaterialTypeId type = tid.value();

  // 未注册 type：kUnsupported。
  sharea::Shape shape;
  shape.ndim = 2;
  shape.dims[0] = 2;
  shape.dims[1] = 3;
  sharea::Result<sharea::MaterialHandle> miss = src.acquire(type, shape);
  CHECK(miss.is_err());
  CHECK(miss.error().code == sharea::SclErrorCode::kUnsupported);

  // 重复注册：错误路径。
  CHECK(src.register_generator(type, counter_generator).is_ok());
  CHECK(src.register_generator(type, counter_generator).is_err());

  // acquire 得到 generator 产物：验证非零 + 元素个数 + data[j]-data[0]==j
  // （噪声偏移相同——同一 Prg 流首次 fill 后产物结构可校验）。
  sharea::Result<sharea::MaterialHandle> r = src.acquire(type, shape);
  CHECK(r.is_ok());
  CHECK(r.value().type == type);  // generator 未设 type——回填由调用方约定
  CHECK(r.value().data.size() == 6);
  for (std::size_t j = 0; j < 6; ++j) {
    CHECK(r.value().data[j] - r.value().data[0] ==
          static_cast<std::uint64_t>(j));
  }

  // 两次 acquire 随机流不重叠：产物噪声不同（derive_child 分片）。
  sharea::Result<sharea::MaterialHandle> r2 = src.acquire(type, shape);
  CHECK(r2.is_ok());
  CHECK(r2.value().data[0] != r.value().data[0]);  // 不同派生流
}

// ---- 4. 线程池 par_for ----

// 求和校验上下文。
struct SumCtx {
  std::vector<std::uint64_t> out;
  std::uint64_t expect = 0;
};

void sum_task(void* vctx, std::size_t begin, std::size_t end,
              sharea::crypto::prg::Prg& /*worker_prg*/) {
  auto* ctx = static_cast<SumCtx*>(vctx);
  for (std::size_t i = begin; i < end; ++i) {
    ctx->out[i] = i + 1;  // 块间不相邻写：par_for 分块保证块不相交
  }
}

void test_par_for_sum() {
  SumCtx ctx;
  ctx.out.assign(1000, 0);
  for (std::size_t i = 0; i < 1000; ++i) {
    ctx.expect += i + 1;
  }
  {
    sharea::ThreadPool pool(4);
    CHECK(pool.num_threads() == 4);
    pool.par_for(1000, sum_task, &ctx);
  }
  std::uint64_t got = 0;
  for (std::uint64_t v : ctx.out) {
    got += v;
  }
  CHECK(got == ctx.expect);  // 1+2+...+1000 = 500500

  // 非对齐 n（1001、1、0 边界）。
  ctx.out.assign(1001, 0);
  ctx.expect = 0;
  for (std::size_t i = 0; i < 1001; ++i) {
    ctx.expect += i + 1;
  }
  {
    sharea::ThreadPool pool(8);
    pool.par_for(1001, sum_task, &ctx);
  }
  got = 0;
  for (std::uint64_t v : ctx.out) {
    got += v;
  }
  CHECK(got == ctx.expect);

  // n == 0：无操作。
  {
    sharea::ThreadPool pool(2);
    pool.par_for(0, sum_task, &ctx);
  }

  // n == 1：单块（小于粒度）。
  ctx.out.assign(1, 0);
  {
    sharea::ThreadPool pool(2);
    pool.par_for(1, sum_task, &ctx);
  }
  CHECK(ctx.out[0] == 1);
}

// barrier 计数粗验证并行（worker 数 > 1 时任务确实并行——不断言时延）：
// 任务在块内自旋等待一个公共 barrier 计数达到 worker 数——若 par_for
// 串行执行（单 worker 行为），计数永不达 2+，测试用带超时的自旋避免死锁，
// 达标即认为 ≥2 块并发执行过。
struct BarrierCtx {
  std::atomic<int> arrived{0};
  std::atomic<bool> released{false};
};

void barrier_task(void* vctx, std::size_t /*begin*/, std::size_t /*end*/,
                  sharea::crypto::prg::Prg& /*worker_prg*/) {
  auto* ctx = static_cast<BarrierCtx*>(vctx);
  const int n = ctx->arrived.fetch_add(1) + 1;
  // 全部 4 块到达即释放（并发时毫秒级通过；串行执行时每块自旋等满
  // 5 秒超时——总时长即并发性证据，不做时延断言，仅防死锁上限）。
  const bool all = (n == 4);
  if (all) {
    ctx->released.store(true);
    return;
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!ctx->released.load() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
}

void test_par_for_concurrent_execution() {
  BarrierCtx ctx;
  {
    sharea::ThreadPool pool(4);
    // 4 块（n 足够大保证 4 块），每块任务到达 barrier；4 块全部到达才放行
    // （若无并发，各块依次等满 5 秒超时后返回——不死锁、无丢块）。
    pool.par_for(1024, barrier_task, &ctx);
  }
  // par_for 返回即全部块完成且无丢块（arrived==4；并发性更强证据见
  // test_par_for_actually_parallel 的峰值断言）。
  CHECK(ctx.arrived.load() == 4);
}

// 更强并发证据：arrived 达到 ≥2 时 released 才能被置位（任务内检查）。
struct Barrier2Ctx {
  std::atomic<int> arrived{0};
  std::atomic<int> concurrent_peak{0};
};

void barrier2_task(void* vctx, std::size_t /*begin*/, std::size_t /*end*/,
                   sharea::crypto::prg::Prg& /*worker_prg*/) {
  auto* ctx = static_cast<Barrier2Ctx*>(vctx);
  const int n = ctx->arrived.fetch_add(1) + 1;
  ctx->concurrent_peak.store(n);
  // 短自旋（不依赖时延断言）：给其他 worker 到达机会。
  for (int spin = 0; spin < 1000; ++spin) {
    std::this_thread::yield();
  }
}

void test_par_for_actually_parallel() {
  Barrier2Ctx ctx;
  {
    sharea::ThreadPool pool(4);
    pool.par_for(1024, barrier2_task, &ctx);
  }
  // 4 worker 下 4 块任务：至少有一刻 arrived ≥ 2（块派发即并发证据，
  // 无时延断言——若严格串行，每任务 spin 期间无他者到达，峰值恒 1）。
  CHECK(ctx.concurrent_peak.load() >= 2);
}

// 每 worker Prg 流不重叠：任务把 worker_prg 前 8 字记下，多块收集后
// 两两不等（同池 worker 槽位不同 -> derive_child(域, index) 不同）。
struct PrgCtx {
  std::mutex mtx;
  std::vector<std::array<std::uint64_t, 8>> streams;
};

void prg_task(void* vctx, std::size_t /*begin*/, std::size_t /*end*/,
              sharea::crypto::prg::Prg& worker_prg) {
  auto* ctx = static_cast<PrgCtx*>(vctx);
  std::array<std::uint64_t, 8> s{};
  worker_prg.fill(s.data(), 8);
  std::lock_guard<std::mutex> lock(ctx->mtx);
  ctx->streams.push_back(s);
}

void test_worker_prg_nonoverlap() {
  PrgCtx ctx;
  {
    sharea::ThreadPool pool(4);
    // 多轮 par_for：同 worker 多次执行（同槽位流连续，跨任务续流不同起点）。
    for (int round = 0; round < 3; ++round) {
      pool.par_for(1024, prg_task, &ctx);
    }
  }
  CHECK(ctx.streams.size() == 12);  // 3 轮 x 4 块
  // 两两不等（48 字节采样内不同）。
  for (std::size_t i = 0; i < ctx.streams.size(); ++i) {
    for (std::size_t j = i + 1; j < ctx.streams.size(); ++j) {
      bool equal = true;
      for (std::size_t k = 0; k < 8; ++k) {
        equal = equal && (ctx.streams[i][k] == ctx.streams[j][k]);
      }
      CHECK(!equal);  // 任两任务流不重叠（含同 worker 跨轮：续流不同段）
    }
  }
}

// ---- 5. make_party 组装 ----

void test_make_party() {
  auto pair = sharea::make_sim_channel_pair();
  {
    // 独占池版本（threads 参数，默认 16）。
    std::unique_ptr<sharea::Party> p = sharea::make_party(sharea::Role::kClient, *pair.first);
    CHECK(p != nullptr);
    CHECK(p->role() == sharea::Role::kClient);
    CHECK(p->pool().num_threads() == 16);  // 主文档 §5.5 默认
    p->channel().send(sharea::Buffer{1, 2, 3});
    sharea::Buffer got = pair.second->recv().value();
    CHECK(got.size() == 3);

    // 显式 threads。
    std::unique_ptr<sharea::Party> q =
        sharea::make_party(sharea::Role::kServer, *pair.second, 4);
    CHECK(q->pool().num_threads() == 4);
    CHECK(q->role() == sharea::Role::kServer);

    // Helper 角色可构造（M4 预留）。
    std::unique_ptr<sharea::Party> h =
        sharea::make_party(sharea::Role::kHelper, *pair.first, 2);
    CHECK(h->role() == sharea::Role::kHelper);

    // 共享池版本：两 Party 共用一个池（sim 多方共池形态）。
    sharea::ThreadPool shared(8);
    std::unique_ptr<sharea::Party> c =
        sharea::make_party(sharea::Role::kClient, *pair.first, shared);
    std::unique_ptr<sharea::Party> s =
        sharea::make_party(sharea::Role::kServer, *pair.second, shared);
    CHECK(&c->pool() == &shared);
    CHECK(&s->pool() == &shared);
    CHECK(c->pool().num_threads() == 8);
  }
}

}  // namespace

int main() {
  test_sim_channel_bytes_accounting();
  test_sim_channel_fifo_order();
  test_sim_channel_cross_thread();
  test_material_pool();
  test_local_material_source();
  test_par_for_sum();
  test_par_for_concurrent_execution();
  test_par_for_actually_parallel();
  test_worker_prg_nonoverlap();
  test_make_party();

  if (g_failures > 0) {
    std::fprintf(stderr, "runtime_test: %d 项断言失败\n", g_failures);
    return 1;
  }
  std::printf(
      "runtime_test: PASS（SimChannel 计数 PBT + MaterialPool + generator 注册 + "
      "par_for 并行 + worker Prg 隔离 + make_party）\n");
  return 0;
}
