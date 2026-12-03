// benchmarks/bench_framework.cpp —— 微基准驱动框架实现（development-plan.md
// §6.1-8；schema 见 benchmarks/SCHEMA.md v1.1——v1.1 新增 network 字段）
//
// 手写 JSON/CSV 序列化（不引第三方依赖）：字段集合与 SCHEMA.md §2/§3 严格
// 一致；输出只含公开元数据（shape/时延/字节数/精度/网络设定，coding-standard §4.8）。
#include "bench_framework.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <string>
#include <vector>

namespace sharea::bench {

namespace {

// JSON 字符串转义（本 schema 值域——标识符/ISO 时间戳，无控制字符；仍按
// 规范转义反斜杠/引号）。
std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      default:
        out += c;  // 值域无控制字符（schema 字段值约束）
    }
  }
  return out;
}

// ISO-8601 UTC 时间戳（无时区库：gmtime 手拼；格式 2026-11-30T12:00:00Z）。
std::string utc_timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
  if (gmtime_r(&now, &tm_buf) == nullptr) {
    return "1970-01-01T00:00:00Z";  // 环境异常兜底（公开元数据）
  }
  // 缓冲 64（> 最长输出 20+1）——format-truncation 告警口径下留足余量。
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                              tm_buf.tm_year + 1900, tm_buf.tm_mon + 1,
                              tm_buf.tm_mday, tm_buf.tm_hour, tm_buf.tm_min,
                              tm_buf.tm_sec);
  if (n < 0 || static_cast<std::size_t>(n) >= sizeof(buf)) {
    return "1970-01-01T00:00:00Z";  // 兜底（公开元数据）
  }
  return buf;
}

// 编译器串（编译期宏；GCC/Clang/MSVC 三档——不引编译器探测库）。
std::string compiler_string() {
#if defined(__clang__)
  return "clang " + std::string(__VERSION__);
#elif defined(__GNUC__)
  return "gcc " + std::string(__VERSION__);
#elif defined(_MSC_VER)
  return "msvc " + std::to_string(_MSC_VER);
#else
  return "unknown";
#endif
}

// arch 串。
const char* arch_string() {
#if defined(__aarch64__) || defined(__ARM_ARCH)
  return "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
  return "x86_64";
#else
  return "unknown";
#endif
}

// 整数转串（std::to_string 即可——此处集中以便统一）。
std::string u64(std::uint64_t v) { return std::to_string(v); }

}  // namespace

namespace {

// host 标注（set_host 可设；默认 "unknown-host"——跨平台不依赖 gethostname）。
std::string g_host = "unknown-host";

// network 标注（set_network 可设；默认 "lan"——SCHEMA.md v1.1 §4-5：
// wan-shaped 要求 tc/netem qdisc 真实生效，netem 不可用时驱动如实标 lan）。
std::string g_network = "lan";

}  // namespace

void set_host(const char* host) {
  g_host = (host != nullptr) ? host : "unknown-host";
}

const char* host_string() { return g_host.c_str(); }

void set_network(const char* network) {
  // 值域约束（SCHEMA.md v1.1）：仅 "lan"/"wan-shaped"；非法值回落 "lan"
  // （标签语义驱动 wan 塑形脚本，非法标签比错误标签更可发现）。
  if (network != nullptr &&
      (std::string(network) == "lan" || std::string(network) == "wan-shaped")) {
    g_network = network;
  } else {
    g_network = "lan";
  }
}

const char* network_string() { return g_network.c_str(); }

const char* security_level_str(SecurityLevel level) {
  switch (level) {
    case SecurityLevel::kSemiHonest:
      return "semi-honest";
    case SecurityLevel::kCovert:
      return "covert";
    case SecurityLevel::kMaliciousAbort:
      return "malicious-abort";
    case SecurityLevel::kMalicious:
      return "malicious";
  }
  return "unknown";
}

std::uint64_t median_of(const std::vector<std::uint64_t>& v) {
  // 调用方契约：v 非空。
  std::vector<std::uint64_t> s(v);  // 拷贝（不动调用方序——迭代顺序敏感统计）
  std::sort(s.begin(), s.end());
  const std::size_t n = s.size();
  if (n % 2 == 1) {
    return s[n / 2];
  }
  return (s[n / 2 - 1] + s[n / 2]) / 2;
}

ChannelCounters channel_delta(IChannel& ch0, IChannel& ch1,
                              const ChannelCounters& baseline) {
  ChannelCounters now;
  // 双方合计口径（SCHEMA.md §4-3：双方对称发送，合计即总线上流量）。
  now.sent = ch0.bytes_sent() + ch1.bytes_sent();
  ChannelCounters d;
  d.sent = now.sent - baseline.sent;
  return d;
}

std::string bench_environment_json(const char* kind) {
  std::string s = "{\n";
  s += "  \"schema\": \"scl-bench/1.1\",\n";
  s += "  \"kind\": \"";
  s += json_escape(kind);
  s += "\",\n";
  s += "  \"environment\": {\n";
  s += "    \"host\": \"";
  s += json_escape(host_string());
  s += "\",\n";
  s += "    \"arch\": \"";
  s += arch_string();
  s += "\",\n";
  s += "    \"compiler\": \"";
  s += json_escape(compiler_string());
  s += "\",\n";
  s += "    \"build_type\": \"";
#if defined(NDEBUG)
  s += "Release";
#else
  s += "Debug";
#endif
  s += "\",\n";
  s += "    \"timestamp_utc\": \"";
  s += utc_timestamp();
  s += "\"\n";
  s += "  }\n";
  return s;
}

std::string record_json(const BenchRecord& r) {
  std::string s = "    {\n";
  s += "      \"op\": \"" + json_escape(r.op) + "\",\n";
  s += "      \"backend\": \"" + json_escape(r.backend) + "\",\n";
  s += "      \"network\": \"" + json_escape(r.network) + "\",\n";
  s += "      \"shape\": \"" + json_escape(r.shape_str) + "\",\n";
  s += "      \"iterations\": " + u64(r.iterations) + ",\n";
  s += "      \"latency\": {\"e2e_ns\": " + u64(r.e2e_ns) +
       ", \"online_ns\": " + u64(r.online_ns) +
       ", \"offline_ns\": " + u64(r.offline_ns) + "},\n";
  s += "      \"comm\": {\"online_bytes\": " + u64(r.online_bytes) +
       ", \"offline_bytes\": " + u64(r.offline_bytes) + "},\n";
  s += "      \"security_level\": \"" + json_escape(r.security_level) + "\",\n";
  s += "      \"accuracy\": {\"kind\": \"" + json_escape(r.accuracy_kind) +
       "\", \"max_abs_err\": " + u64(r.max_abs_err) + ", \"match_rate\": " +
       [&] {
         char buf[32];
         std::snprintf(buf, sizeof(buf), "%.6f", r.match_rate);
         return std::string(buf);
       }() +
       "}\n";
  s += "    }";
  return s;
}

std::string results_json(const char* kind, const std::vector<BenchRecord>& records) {
  std::string s = bench_environment_json(kind);
  s += ",\n  \"records\": [\n";
  for (std::size_t i = 0; i < records.size(); ++i) {
    s += record_json(records[i]);
    if (i + 1 < records.size()) {
      s += ",";
    }
    s += "\n";
  }
  s += "  ]\n}\n";
  return s;
}

std::string results_csv(const std::vector<BenchRecord>& records) {
  std::string s =
      "op,backend,network,shape,iterations,e2e_ns,online_ns,offline_ns,"
      "online_bytes,offline_bytes,security_level,accuracy_kind,max_abs_err,"
      "match_rate\n";
  for (const auto& r : records) {
    char rate[32];
    std::snprintf(rate, sizeof(rate), "%.6f", r.match_rate);
    s += r.op + "," + r.backend + "," + r.network + "," + r.shape_str + "," +
         u64(r.iterations) + "," + u64(r.e2e_ns) + "," + u64(r.online_ns) +
         "," + u64(r.offline_ns) + "," + u64(r.online_bytes) + "," +
         u64(r.offline_bytes) + "," + r.security_level + "," + r.accuracy_kind +
         "," + u64(r.max_abs_err) + "," + rate + "\n";
  }
  return s;
}

}  // namespace sharea::bench
