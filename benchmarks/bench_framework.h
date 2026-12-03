// benchmarks/bench_framework.h —— 微基准驱动框架（development-plan.md §6.1-8、
// §4.3 kernel 级微基准=库特色核心交付物；coding-standard.md §7.1 没有测量
// 就没有优化）
//
// 输出 schema：benchmarks/SCHEMA.md（v1.1——字段定义、测量口径、CSV/JSON
// 双格式；v1.1 新增 network 字段，旧字段不动）。本框架只产 SCHEMA.md 定义
// 的字段（手写 JSON/CSV 序列化，不引第三方依赖）。
//
// 测量口径（SCHEMA.md §4 冻结）：
// - steady_clock 计时；预热 ≥1 次后 iterations 次取中位数；
// - 离线/在线拆分：offline = kernel.offline 调用时延、online = kernel.online
//   调用时延、e2e = 合计；
// - 通信量：跑前记录 IChannel 计数器基线，跑后取差，双方合计
//   （唯一来源 = IChannel 计数器，主文档 §5.5——kernel 不得自行统计）；
// - dealer 物料生成不计入（M1 dealer 式；M2 IKNP 交互式生成时计入）；
// - network 字段（v1.1）：set_network 标注（lan 默认 / wan-shaped 需
//   tc/netem qdisc 真实生效——netem 不可用时驱动如实标 lan）。
//
// 本目录（benchmarks/）不是 src/ 库代码：check-threads（std::thread）/
// check-stdout（printf 输出）只扫 src/crypto|share|ops；基准驱动是终端
// 工具，printf 合法（输出仅公开元数据，§4.8）。
#ifndef SHAREA_BENCHMARKS_BENCH_FRAMEWORK_H_
#define SHAREA_BENCHMARKS_BENCH_FRAMEWORK_H_

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "registry/backend.h"
#include "runtime/channel.h"

namespace sharea::bench {

// ---- 记录结构（SCHEMA.md §2 records[] 元素的内存形态）----
struct BenchRecord {
  std::string op;
  std::string backend;
  std::string network = "lan";  // 网络设定（SCHEMA.md v1.1）："lan"/"wan-shaped"
  std::string shape_str;     // 紧凑形状串（SCHEMA.md §3："512x1024x512"/"n=1000"）
  std::uint32_t iterations = 0;
  std::uint64_t e2e_ns = 0;      // 中位数（offline+online）
  std::uint64_t online_ns = 0;   // 中位数
  std::uint64_t offline_ns = 0;  // 中位数
  std::uint64_t online_bytes = 0;   // 双方合计口径（SCHEMA.md §4-3）
  std::uint64_t offline_bytes = 0;
  std::string security_level;  // "semi-honest"/...（BackendMeta.security）
  std::string accuracy_kind;   // "exact-match"/"within-tolerance"
  std::uint64_t max_abs_err = 0;
  double match_rate = 1.0;
};

// SecurityLevel 枚举 -> schema 串（SCHEMA.md §2 值域）。
const char* security_level_str(SecurityLevel level);

// 中位数（偶数个取中间两数平均；迭代 ≥2 时使用，1 次即该值）。
std::uint64_t median_of(const std::vector<std::uint64_t>& v);

// 通道计数器快照（双方端口合计口径）。
struct ChannelCounters {
  std::uint64_t sent = 0;  // bytes_sent(p0) + bytes_sent(p1)
};
ChannelCounters channel_delta(IChannel& ch0, IChannel& ch1,
                              const ChannelCounters& baseline);

// 稳定时钟计时辅助（steady_clock，SCHEMA.md §4-1）。
using SteadyClock = std::chrono::steady_clock;
inline std::uint64_t ns_since(const SteadyClock::time_point& t0) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0)
          .count());
}

// ---- 输出（手写序列化，SCHEMA.md §2/§3）----
//
// 环境元数据（environment 块）：host/arch/compiler/build_type/timestamp_utc。
// host：驱动 main 可 set_host("ncs-aarch64") 显式标注（跨平台不依赖
// <unistd.h> gethostname——Windows 构建同样可用）；未设时 "unknown-host"。
void set_host(const char* host);
const char* host_string();

// 网络设定标注（SCHEMA.md v1.1 network 字段）：驱动 main 按运行环境标注。
// 值域约束（SCHEMA.md §4-5）："lan"（默认）/ "wan-shaped"（要求 tc/netem
// qdisc 在运行期间真实生效——netem 不可用时驱动不得标 wan-shaped，如实 lan）。
void set_network(const char* network);
const char* network_string();

// 编译器串由编译期宏拼（__VERSION__ / _MSC_VER——不引编译器探测库）。
std::string bench_environment_json(const char* kind);

// 单条记录 -> JSON 对象行（无换行；缩进 4 空格，数组内一层）。
std::string record_json(const BenchRecord& r);

// 全部记录 -> 完整 JSON 文档（SCHEMA.md §2 顶层结构）。
std::string results_json(const char* kind, const std::vector<BenchRecord>& records);

// 全部记录 -> CSV 文档（SCHEMA.md §3：表头 + 一行一条）。
std::string results_csv(const std::vector<BenchRecord>& records);

}  // namespace sharea::bench

#endif  // SHAREA_BENCHMARKS_BENCH_FRAMEWORK_H_
