# Benchmark 输出 Schema（v1.1，2026-12-03 bump）

**依据**：development-plan.md §6.1-8（"JSON/CSV schema 在此冻结"）、§4.3（kernel 级微基准=库特色核心交付物）、§4.8（benchmark 输出只含公开元数据）；coding-standard.md §7.1（没有测量就没有优化）。

本文件冻结微基准与端到端基准的**统一输出字段**——schema 冻结后各家（算子 × 后端）输出才可直接对比。改动本文件视同改规范（development-plan §0 流程）。

**版本历史**：
- v1.0（2026-11-30，M1-6.1-8 冻结）：初版字段集合（op/backend/shape/latency/comm/security/accuracy）。
- **v1.1（2026-12-03，债务批次 2）**：新增 `network` 字段（`lan`/`wan-shaped`，§4-5 预留位兑现——v1.0 §4-5 注明"M2 加 network 字段时 bump schema 版本"）。向后兼容：旧字段不动；v1.0 输出读入方按缺省 `network=lan` 解释。

## 1. 记录粒度

一条记录 = 一个 (算子, 后端, 形状, 网络设定) 组合在该环境的一次基准运行汇总（迭代 N 次的统计）。

## 2. JSON 字段（`benchmarks/results/*.json`）

顶层为一个对象：

```json
{
  "schema": "scl-bench/1.1",
  "kind": "micro" | "e2e",
  "environment": {
    "host": "ncs-aarch64",
    "arch": "aarch64",
    "compiler": "gcc 10.3.1",
    "build_type": "Release",
    "timestamp_utc": "2026-11-30T12:00:00Z"
  },
  "records": [
    {
      "op": "matmul",
      "backend": "ot",
      "network": "lan",
      "shape": {"M": 512, "K": 1024, "N": 512},
      "iterations": 5,
      "latency": {
        "e2e_ns": 123456789,
        "online_ns": 23456789,
        "offline_ns": 98765432
      },
      "comm": {
        "online_bytes": 65536,
        "offline_bytes": 131072
      },
      "security_level": "semi-honest",
      "accuracy": {
        "kind": "exact-match" | "within-tolerance",
        "max_abs_err": 0,
        "match_rate": 1.0
      }
    }
  ]
}
```

### 字段定义（全部为公开元数据，§4.8 合法：shape/时延/字节数/精度）

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | string | 固定 `"scl-bench/1.1"` |
| `kind` | string | `micro`（kernel 级）/ `e2e`（端到端模型） |
| `environment.host` | string | 环境标识（如 `ncs-aarch64`） |
| `environment.arch` | string | `aarch64` / `x86_64` |
| `environment.compiler` | string | 编译器与版本 |
| `environment.build_type` | string | CMake build type（Release） |
| `environment.timestamp_utc` | string | ISO-8601 UTC |
| `records[].op` | string | 算子名（注册表 op_name：`matmul`/`relu`/…） |
| `records[].backend` | string | 后端名（注册表 backend_name：`ot`/`fss`/…） |
| `records[].network` | string | 网络设定：`lan`（loopback，未塑形） / `wan-shaped`（tc/netem 塑形，§4-5）。v1.0 输出缺省解释为 `lan` |
| `records[].shape` | object | 形状参数（公开）；matmul: `{M,K,N}`；relu: `{elems}`；e2e: `{layers, dims:[...]}` |
| `records[].iterations` | int | 计时迭代次数（含预热后） |
| `latency.e2e_ns` | int | 端到端时延（offline+online 合计；单次迭代中位数，纳秒） |
| `latency.online_ns` | int | 在线阶段时延（纳秒） |
| `latency.offline_ns` | int | 离线阶段时延（纳秒；dealer 物料生成不计入 kernel 离线时延——只计 kernel.offline 调用） |
| `comm.online_bytes` | int | 在线通信量（字节；**唯一来源 = IChannel::bytes_sent() 计数器**，主文档 §5.5；双方合计口径见 §4） |
| `comm.offline_bytes` | int | 离线通信量（字节；同上。M1 dealer 模式下为 0——dealer 经内存入池不经信道，如实记录） |
| `security_level` | string | 从 BackendMeta.security 取：`semi-honest`/`covert`/`malicious-abort`/`malicious` |
| `accuracy.kind` | string | `exact-match`（逐元素严格相等）/ `within-tolerance`（定点容限内） |
| `accuracy.max_abs_err` | int | 对拍最大绝对误差（定点整数单位；exact-match 时为 0） |
| `accuracy.match_rate` | double | 预测一致率（e2e）或元素级匹配率（micro），[0,1] |

**禁止字段**：任何秘密相关值（份额内容、密钥、明文数据）不得出现在输出（coding-standard §4.8）。

## 3. CSV 字段（`benchmarks/results/*.csv`）

一行一条记录，表头固定（与 JSON 字段一一对应，扁平化）：

```
op,backend,network,shape,iterations,e2e_ns,online_ns,offline_ns,online_bytes,offline_bytes,security_level,accuracy_kind,max_abs_err,match_rate
matmul,ot,lan,512x1024x512,5,123456789,23456789,98765432,65536,0,semi-honest,exact-match,0,1.0
```

- `network`：`lan` / `wan-shaped`（v1.1 新增列；v1.0 CSV 无此列，读入方按缺省 `lan` 解释）；
- `shape`：紧凑串（matmul `MxKxN`；relu `n=<elems>`；e2e `layers=<k>`）；
- 其余字段同 JSON；环境元数据不进 CSV（CSV 供论文表格直接引用，环境在配套 JSON/报告中）。

## 4. 测量口径（冻结）

1. **计时**：`std::chrono::steady_clock`；预热 ≥1 次后计 `iterations` 次取**中位数**（简单环境抖动鲁棒；M2 基线回归门可加均值/分位）；
2. **离线/在线拆分**：offline = `kernel.offline(ctx)` 调用时延；online = `kernel.online(ctx, args)` 时延；e2e = 两者合计；
3. **通信量**：跑前记录 IChannel 计数器基线，跑后取差值；**双方端口计数合计**（`bytes_sent(p0)+bytes_sent(p1)`——双方对称发送，合计即总线上流量）；
4. **dealer 物料生成不计入 offline 时延**（M1 dealer 式：物料生成的"真实"协议语义是 M2 IKNP 交互式生成——届时才计入在线/离线通信与时延）；如实记录 `offline_bytes=0`；
5. **网络设定**（v1.1 兑现 v1.0 预留位）：`lan` = loopback 本地模式（development-plan §4.2——NCS loopback 是 LAN 基准的合法口径）；`wan-shaped` = loopback + `tc qdisc ... netem` 塑形（§4.2 WAN 400Mbps/40ms 口径，`tools/run-bench-wan.sh`）。**wan-shaped 要求 qdisc 在基准运行期间真实生效**——netem 不可用（无 root/tc）时不得标 `wan-shaped`，如实标 `lan`（未塑形，驱动网络参数仅标签语义）。

## 5. 文件布局

- 结果文件输出到 `benchmarks/results/`（`.gitignore` 全部结果，保留**一个样例 JSON** 入库作为 schema 实例）；
- 命名：`<bench>_<host>_<arch>_<YYYYMMDD>.{json,csv}`（如 `matmul_ncs_aarch64_20261130.json`）；WAN 塑形跑可加 `_wan` 后缀（如 `pika_ncs_aarch64_20261203_wan.json`）；
- 驱动：`benchmarks/bench_framework.{h,cpp}`（计时/迭代/序列化，手写 JSON——不引第三方依赖）；`bench_matmul.cpp`、`bench_relu.cpp` 为代表性形状驱动；
- WAN 塑形：`tools/run-bench-wan.sh`（tc/netem qdisc 挂接 → 跑基准 → 撤销 qdisc；root 不可用时 --dry-run 输出 tc 命令序列）。
