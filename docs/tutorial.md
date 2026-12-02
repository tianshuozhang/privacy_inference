# libsharea 教程（M5-6.6-2）

配套：[README](../README.md) · [开发文档](development-plan.md) · [代码规范](coding-standard.md) · [PROGRESS](../PROGRESS.md)

本教程覆盖三个主题：**Quickstart**（5 分钟跑通）、**写自己的协议后端**（研究者路线）、**三层正确性验证怎么跑**（贡献者路线）。

---

## 1. Quickstart：5 分钟跑通一次安全推理

```bash
git clone https://github.com/tianshuozhang/libsharea.git && cd libsharea
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure        # 29 个测试

python3 examples/mnist_lenet/gen_data.py
./build/examples/mnist_lenet examples/mnist_lenet/lennet_fc_data.bin
```

预期输出：`10/10 predictions match (100.0%); max |logit err| = 0`。
这就是一次完整的 2PC 推理：client 持输入份额、server 持权重，
双方经 OT-based MatMul + FSS-based ReLU 完成计算，互不泄露。

**核心认知**（与端到端框架的差异）：本库暴露的是**算子**不是"模型"。
你把模型拆成算子链自己编排（或用 pybind 的 Python API）：

```cpp
using namespace sharea;
SecureMatMul mm({.M = 512, .K = 1024, .N = 512}, "ot");   // 后端是个字符串
mm.offline(party, pool);
auto y = mm.online(party, {share_arg(x), local_plain(W)});
```

## 2. 写自己的协议后端（研究者路线）

三步，库核心零改动（§5.3 机制一）：

**第一步**：实现 `IBackendKernel`（放 `ops/backends/<你的协议名>/`）：

```cpp
class MyMatMul final : public sharea::IBackendKernel {
 public:
  Status bind(const void* params) override;          // 形状参数
  Status offline(PartyCtx&, MaterialPool&) override; // 输入无关阶段
  Result<std::vector<Share>> online(PartyCtx&,       // 轻量交互阶段
                                    const InputArg* args, std::size_t n) override;
  BackendMeta meta() const override;                 // 安全档声明（强制）
};
```

**第二步**：`SCL_REGISTER_BACKEND("matmul", "mymul", MyMatMul)`（只允许在 .cpp）。

**第三步**：跑三层验证（下一节）+ 微基准（`bench_framework` 注册表自动遍历你的后端）。

**注意 meta() 的安全档声明**：`SecurityLevel::kSemiHonest/kMaliciousAbort/...`
会被调度器强制（`runtime/scheduler.h check_chain_security`——低于管线
安全档的后端被拒绝）。写错了安全声明=安全归因失真。

**五条铁律**（来自本库开发史上的真实 bug，`docs/coding-standard.md` 全文）：
1. **份额加公开常数只一方承担**（`is_p0` 全量、另一方加 0）——历史 7 处同型 bug；
2. 物料账单以**实际 acquire 逐次数**为准（不是头注估算）；
3. 同函数多次 `SCL_TRY` 会 shadow——第 2 次起手动解包；
4. `int→size_t` 全显式 cast（`-Werror=sign-conversion` 门）；
5. 输出份额 scale 语义在头注声明（调用链按头注衔接，如 gelu 输出 scale 20）。

## 3. 三层正确性验证怎么跑（贡献者路线）

每个 kernel PR 必须过三层（coding-standard §8）：

| 层 | 命令 | 验证什么 |
|---|---|---|
| 1. 明文对拍 | `ctest -R transformer_test` 等 | 协议结果 vs 明文 oracle（exact/预算容差）|
| 2. 协议仿真 | 同上（测试内 SimPair 双线程跑两方）| 全链两方交互语义 |
| 3. 真实网络 | `ctest -R net_test` | TcpChannel loopback 跨进程 |

**写一个新 kernel 测试的最小模板**：抄 `tests/ops_test.cc` 的任一组
（SimPair + dealer 物料 + run_pair_collect + reveal 对拍），改算子名/形状/账单。

**恶意安全（M4 档一）验证**：`tests/mac_test.cc`（MAC 篡改检出）+
`tests/adversary_test.cc`（在线 deviate 数值效果）是参考——你的后端
接入 `VerifySession` 钩位后即可复用这套注入框架。

**微基准**：`benchmarks/bench_framework.h`——驱动自动遍历注册表里的
你的后端，输出 scl-bench/1.0 schema 的 JSON/CSV（与全部既有后端同口径可比）。

---

**环境备注**：主验证环境为 aarch64（160 核，NCS）；pybind11 需
`-Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)`；SEAL 后端需
预构建（`docs/seal-trybuild-m1.md` 流程）。
