<div align="center">

# 🔒 SecureComputeLib

**Kernel-level, protocol-pluggable secure inference library**
**kernel 级、协议后端可插拔的安全推理基础运算库**

![C++20](https://img.shields.io/badge/C++-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-%E2%89%A53.16-064F8C?style=flat-square&logo=cmake&logoColor=white)
![Security](https://img.shields.io/badge/security-semi--honest%20%7C%20M4%20malicious%20planned-green?style=flat-square)
![Tests](https://img.shields.io/badge/ctest-15%2F15-brightgreen?style=flat-square)

</div>

---

## 📖 Overview · 简介

**English** — A secure-inference **base-computation library** for security researchers: every neural-network operator (MatMul / Conv / ReLU / Transformer ops) is exposed as a kernel with **pluggable cryptographic protocol backends** (OT / HE / FSS / GC / 3PC / TEE-preprocess). Use it to benchmark protocols apples-to-apples, swap backends, or plug in your own protocol without touching library core. Client–server 2PC is the main axis (server holds weights, client holds input), with explicit **offline/online two-phase** materialization (OT correlations, FSS keys, Beaver triples) as a first-class citizen.

**中文** — 面向安全研究者的安全推理**基础运算库**：每个神经网络算子（MatMul / Conv / ReLU / Transformer 算子）都是 kernel，**密码协议后端可插拔**（OT / HE / FSS / GC / 3PC / TEE 预处理）。用统一微基准公平对比协议、替换后端，或把自己的协议作为后端插入而无需改动库核心。主轴为 client–server 2PC（server 持权重、client 持输入），**在线/离线两阶段**显式化（OT 相关随机性、FSS key、Beaver triple 的生成/池化/调度是一等公民）。

> 与 SecretFlow-SPU（编译器黑盒）不同，本库是 **kernel 级白盒**：协议内部可见、可换、可测——类似 BLAS 之于 PyTorch。

## 🧩 Status · 当前状态（M1 已验收）

| 里程碑 | 内容 | 状态 |
| --- | --- | --- |
| **M1** | 2PC 基座：AES-CTR PRG（NEON）、NP Base OT + IKNP/KOS、DCF、AdditiveShare + 概率截断、SecureMatMul("ot") + SecureReLU("fss")、MNIST LeNet fc 链端到端、微基准框架 | ✅ ctest 15/15 |
| **M2** | Silent OT、HE(BFV) MatMul（SEAL 已在 aarch64 试编译通过）、Conv im2col、GC 比较、edBits 截断对比、CIFAR ResNet-18 | 🚧 进行中 |
| **M3** | Transformer 算子全套（GELU/Softmax/LayerNorm/Embedding）、BERT-base、pybind11 | 📋 计划 |
| **M4** | 3PC 后端、malicious 安全（Fusion 指定方恶意 + SMASH 双方恶意路线）、TEE 预处理后端 | 📋 计划 |
| **M5** | 文档、教程、开源发布（Apache-2.0） | 📋 计划 |

## 🚀 Quick Start · 快速开始

```bash
# 构建（Linux / aarch64；NCS gcc 10.3 验证）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure     # 15/15

# MNIST LeNet fc 链端到端（两方仿真 vs 明文对拍）
python3 examples/mnist_lenet/gen_data.py        # 合成数据（固定种子）
./build/examples/mnist_lenet examples/mnist_lenet/lennet_fc_data.bin

# kernel 级微基准（统一 JSON/CSV 输出，schema 已冻结）
./build/benchmarks/bench_matmul ncs-aarch64 json
./build/benchmarks/bench_relu   ncs-aarch64 json
```

### 写自己的算子（用户视角）

```cpp
// 输入形态：Share / 本方明文 / 公开常量（development-plan.md §5.5）
scl::ops::SecureMatMul mm({.M = 512, .K = 1024, .N = 512}, "ot");
mm.offline(party, pool);
auto y = mm.online(party, {scl::share_arg(x), scl::local_plain(W)});
```

### 插入自己的协议后端（研究者视角，库核心零改动）

```cpp
// 放 ops/backends/mymul/，实现 IBackendKernel 并注册即可
class MyMatMul : public scl::IBackendKernel { /* ... */ };
SCL_REGISTER_BACKEND("matmul", "mymul", MyMatMul);
```

## 📁 Structure · 目录结构

```text
SecureComputeLib
├── src/
│   ├── registry/      # 纯数据类型 + 后端注册表（SecurityLevel 元数据强制）
│   ├── crypto/        # 协议原语：prg / ot(NP+IKNP+KOS) / fss(DCF) / he / garble
│   ├── share/         # 份额代数：AdditiveShare / 截断 / 量化 / A↔B
│   ├── ops/           # 算子 kernel 壳 + backends/<proto>/（协议×算子组合体）
│   ├── runtime/       # Party / IChannel(Sim+TCP) / MaterialPool / 线程池
│   └── api/           # 公开 API（pybind11 于 M3 接入）
├── benchmarks/        # kernel 级微基准（schema scl-bench/1.0 已冻结）+ SCHEMA.md
├── tests/             # ctest ×15：单元/明文对拍、sim 协议仿真、net 真实网络
├── examples/          # MNIST LeNet fc 链端到端
├── docs/              # development-plan / coding-standard / survey / SEAL 试编译
├── tools/             # CI 检查脚本（依赖方向/随机源/CT 标签/秘密 stdout…）
└── legacy/            # 三年前的 2PC+TEE 实验代码（只读存档，历史基线）
```

## 🧪 Correctness · 正确性三层验证（每 kernel PR 必附）

1. **明文对拍** — vs 明文/NumPy 定点运算（exact-match 断言）；
2. **协议仿真** — 单进程两方仿真（SimChannel），全链对拍明文 oracle；
3. **真实网络** — TcpChannel loopback 跨进程（tests/net）。

密码原语另有：NIST KAT（AES FIPS-197 / SP 800-38A）、DCF 16-bit 全遍历 65536 点 + 1000 组 PBT、KOS 篡改检出、常量时间函数清单（docs/ct-inventory.md）。

## 📚 Key Docs · 关键文档

- [`docs/development-plan.md`](docs/development-plan.md) — 开发文档 v1.3（架构/耦合/扩展性/M1–M5 任务分解/多 Agent 编排协议），文档驱动开发
- [`docs/coding-standard.md`](docs/coding-standard.md) — C++ 代码规范（MPC 特有：常量时间/安全擦除/随机源/环绕标注/秘密日志禁令）
- [`docs/survey-2026-11.md`](docs/survey-2026-11.md) — 前沿调研（CrypTFlow2/Pika/Grotto/BumbleBee/BLB/SMASH 技术路线）
- [`benchmarks/SCHEMA.md`](benchmarks/SCHEMA.md) — 微基准统一输出 schema（scl-bench/1.0）

## 📊 Sample Benchmarks · 基准样例（NCS aarch64, gcc 10.3.1, Release）

| op | backend | shape | e2e | online comm | accuracy |
| --- | --- | --- | --- | --- | --- |
| matmul | ot | 64×64×64 | 0.35 ms | 128 KB | exact 100% |
| matmul | ot | 128×128×128 | 3.7 ms | 512 KB | exact 100% |
| matmul | ot | 512×1024×512 | 2.63 s | 16 MB | exact 100% |
| relu | fss | n=1e3 | 0.70 s | 48 KB | exact 100% |
| relu | fss | n=1e6 | 700 s ⚠️ | 48 MB | exact 100% |

> ⚠️ relu 为 DCF **参考实现**（正确性优先，M1 未优化）；M2 做 SIMD/批量优化后重测。完整数据见 `benchmarks/results/`。

## 📜 License · 许可

Apache-2.0（目标；M5 发布时正式落地）。三方依赖：Microsoft SEAL (MIT)、OpenSSL (Apache-2.0)。

---

<div align="center">
<sub>Built with 🧷 by the SecureComputeLib project · 文档驱动开发（doc-driven, CI-enforced）</sub>
</div>
