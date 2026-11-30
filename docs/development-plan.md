# SecureComputeLib 开发文档

**版本**：v1.3（v1.2 基础上按 §0 流程落地修订 §5.3 IBackendKernel 签名三项：online 返回 Result、新增 bind()、指针计数代替 span——M1-6.1-7 NCS 实测驱动的必要修订，理由见 §5.3 注记）
**日期**：2026-11-30
**评审记录**：v0.2 经独立架构评审（MPC 系统架构师角色），按"必须修改的最小集合"9 项全部落实，缺陷 #1~#11 已修复或显式标注；v1.0 冻结，据此编码。
**状态**：已冻结 → **严格按照本文档编码**，任何偏离须先改文档再改代码（文档驱动开发）
**前身**：本仓库原 2PC+TEE 推理实验（迁入 `legacy/`，作为历史基线，不再演进）
**配套文档**：`docs/survey-2026-11.md`（技术路线调研与来源）；`docs/coding-standard.md`（C++ 代码规范专章，与本文档同级约束力）

---

## 0. 文档使用规约（先读）

1. 本文档是**唯一开发依据**：代码结构、模块边界、接口签名、里程碑验收均以本文档为准；
2. **变更流程**：任何架构级改动（新增/删除模块、改接口、改依赖方向）必须先提交文档修订（版本号 +0.1，注明日期与理由），评审后才动代码；
3. **术语表**：`kernel`（算子级安全计算实现）、`backend`（一个 kernel 的某条协议实现）、`material`（离线预处理产物，如 OT 相关随机性、FSS key、Beaver triple）、`party`（协议参与方角色）；
4. 标注 `[M1]`/`[M2]`… 的条目表示该设计在哪个里程碑落地；未标注的为总体设计。

---

## 1. 项目定位

### 1.1 一句话定位
**面向安全研究者的安全推理基础运算库**：把"神经网络算子 × 密码协议后端"做成 kernel 级可插拔组件，提供卷积、全连接、Transformer 全算子的安全实现，供安全研究者直接使用、替换后端、跑统一基准、做二次开发。

### 1.2 与现有工作的差异化

| 系统 | 形态 | 不满足点 |
|---|---|---|
| SecretFlow-SPU | 编译器驱动 VM（XLA→协议黑盒） | 协议内部不可见、难替换、难做协议研究 |
| CrypTen | PyTorch 层封装，仅 3PC RSS | 协议单一、性能弱、维护缓慢 |
| MP-SPDZ | 协议全但面向通用电路 | 无 Conv/Attention kernel、无 ML 算子级基准 |
| Cheetah/Pika 等论文代码 | 研究原型，单一协议、不可组合 | 工程性差、无法作为库被复用 |

**本库的三个关键词**：
1. **kernel 级**：暴露 `SecureMatMul(shape, backend="he"|"ot"|"ss3pc")` 这样的算子接口，而非"把整个模型给我编译"；
2. **协议可插拔**：同一算子多种后端实现，统一接口、统一 benchmark，可对比、可替换、**可新增**（研究者实现自己的协议后端无需改库核心）；
3. **在线/离线两阶段显式化**：预处理物料的生成、池化、调度是库的一等公民，可单独研究离线阶段。

### 1.3 目标用户与场景
- 密码学/安全研究者：对比/改进协议、复现论文数字、把新协议作为后端插入本库直接跑全模型；
- 隐私计算工程师：C++/Python API 嵌入自己的推理服务；
- 论文作者：用统一 kernel 级微基准公平评价新协议。

### 1.4 非目标（明确不做，及理由）
- 不做端到端"上传模型即安全推理"的产品化平台（SecretFlow 的定位）；
- 不做 FL：信任模型根本不同（FL 靠组织信任的可信聚合，本库是密码学信任），且 Flower/TFF/OpenFL 已覆盖 FL 基础设施；
- 不做 PSI：SAP nested-hashing-psi、libPSI、MP-SPDZ 内置全族已成熟，且 PSI 性能核心在 cuckoo hashing/通信调度，与推理 kernel 不共享代码路径。**但 `crypto/ot` 的 batch 接口暴露 raw correlate 形式**，未来 PSI 可另立模块复用，不堵死扩展；
- 不做安全训练（secure training），只做推理算子；
- 不做 ZK 推理（zkML 另一条生态）。

> "kernel 级可插拔安全推理库是生态空缺"是**项目判断**而非公认事实。排除法：MOTION2NX kernel 级但绑 GPU；SPU 可插拔但是编译器黑盒；MP-SPDZ 无 ML kernel；CrypTen 仅 3PC。M1 后用实际产出验证。

---

## 2. 技术路线

### 2.1 总体技术选型

**计算模型**：client-server 2PC 为主轴（server 持权重、client 持输入，semi-honest 起步），3PC 为高性能档，TEE 预处理为可选加速档。恶意安全为 M4 正式交付目标（详案见 §7）。

**算术体系**：定点环 `Z_{2^64}`（主）、`Z_{2^32}`（小环，Nimbus 路线）；定点编码 `x_real = x_int / 2^s`，s 默认 14 可配；**不用浮点**。

**两阶段范式**：所有协议拆 `offline()`（输入无关）与 `online()`（轻量交互）；离线物料由 `MaterialPool` 统一管理（§5.4）。

### 2.2 各算子类技术路线

#### 线性层（MatMul / Conv）
| 后端 | 技术 | 通信 | 参考 | 里程碑 |
|---|---|---|---|---|
| `ot` | 预处理 OT + 在线一次通信 | O(m·n) | CrypTFlow2 | M1 |
| `he` | BFV/CKKS 密文×明文矩阵乘+旋转打包 | O(m·n)·log | Cheetah/BumbleBee | M2 |
| `ss3pc` | RSS 3PC | O(m·n) | ABY3/Falcon | M4 |
| `tee` | TEE 离线生成 Beaver triple | O(m·n) | Otak | M4 |

Conv 统一 im2col → MatMul（正确性优先），后续优化直接卷积 kernel。

#### 非线性层（ReLU / MaxPool / 比较 / 截断）
| 后端 | 技术 | 在线轮数 | 参考 | 里程碑 |
|---|---|---|---|---|
| `fss` | DCF | 1 轮、每元素 1 ring 元素 | Pika/SIGMA | M1 |
| `gc` | 半门混淆电路（Millionaires'） | 1 轮 | CrypTFlow2 | M2 |
| `poly` | 低次多项式近似 | 0 轮（三元组） | SecFormer | M3 |
| `ss3pc` | 3PC 比较/truncation | 1 轮 | Falcon | M4 |

DReLU 是非线性底座：ReLU = DReLU·x，MaxPool = 逐对比较，截断 = 与 2^s 比较。**FSS/DCF 是默认路线和第一个重点**。

#### Transformer 算子 `[M3]`
GELU（分段多项式或 FSS 查表）、Softmax（安全 exp + Newton/Barret 除法）、LayerNorm（Goldschmidt 开方）、Embedding（OT/FSS 查表）、Attention（线性层复用 + 算子融合减少 share↔密文转换，BLB 路线）。

#### 秘密分享与转换
Additive `Z_{2^k}`（主）、Boolean（位级）、A↔B 转换（edBits/daBits, Rotaru–Wood 一系）。
**截断路线二选一，M1 期间定稿**：概率截断（Bicoptor/Grotto 路线，含误差修正）或确定性截断（edBits 路线）。注意：Bicoptor 本身走概率截断+在线修正，并非确定性截断。**Z64 + s=14 下必须保留 headroom 位**（环顶留位防溢出，这是精度验收 <0.5% 的工程依据，量化工具按此实现）。

### 2.3 底层原语自建 vs 依赖
| 原语 | 决策 | 理由 |
|---|---|---|
| AES/PRG | 自建（AES-NI/ARM CE 汇编级） | 全库性能底座 |
| OT (IKNP/KOS) | 自建 | FSS/OT 后端核心 |
| Silent OT | 自建 | 离线通信降 1~2 个数量级，M2 |
| FSS (DPF/DCF) | **自建（核心资产）** | 非线性路线根本 |
| HE | 封装 SEAL | 成熟库，不自研 NTT |
| GC | 自建（半门） | 比较后端 |
| 通信 | 自建（批量/流水线/异步） | MPC 性能一半在通信调度 |

### 2.4 语言与工程栈
C++20 核心（NEON/AVX 双后端）；CMake ≥3.16；pybind11（M3 起）；GoogleTest + 协议仿真器；CI = NCS 编译脚本 + GitHub Actions（x86 交叉验证）。

---

## 3. 对标与参考

### 3.1 性能目标线
| 对标 | 指标 | 达标定义 |
|---|---|---|
| Pika (USENIX'23) | ResNet-50 LAN ~1s 级 | M2 同数量级 |
| Cheetah (USENIX'22) | 通信量 | M2 对齐数量级 |
| PUMA (SPU) | BERT-base 分钟级 | M3 同数量级 |
| Falcon (3PC) | 3PC 吞吐 | M4 3PC 后端对齐 |
| MD-ML/SMASH 系 | malicious 档性能 | M4 malicious 版开销 ≤3× semi-honest |

### 3.2 代码级参考（学协议，不抄代码）
SPU（分层/测试方法）、MP-SPDZ（协议规范写法，**GPL：只读不抄**）、libOTe（Silent OT）、SEAL（HE 后端）、论文 artifact（Pika/Cheetah/BOLT/BLB 复现口径）。目标许可 Apache-2.0。

---

## 4. Benchmark 方案

### 4.1 模型与数据集
| 阶段 | 模型 | 数据集 | 对齐 |
|---|---|---|---|
| M1 | LeNet、MiniONN | MNIST | 复现 legacy 功能（去 TEE） |
| M2 | ResNet-18/50、VGG-16 | CIFAR-10→ImageNet(subset) | Pika/Cheetah |
| M3 | BERT-base、GPT-2-small | GLUE 子任务 | PUMA/BOLT/BLB |
| M4 | 3PC 档 + malicious 档 | 同上 | Falcon；MD-ML/SMASH 口径 |

### 4.2 网络设定（对齐论文口径）
LAN 5Gbps/RTT 0.02ms（NCS loopback + tc/netem 塑形）；WAN 400Mbps/RTT 40ms。报告：端到端/在线/离线时延、在线/离线通信量、精度（与明文差 <0.5%）。

### 4.3 kernel 级微基准（本库特色）
每算子 × 每后端独立计时（形状参数化），输出统一 JSON/CSV 供论文直接引用。**这是"统一基准"定位的核心交付物。**

### 4.4 正确性验证三层
1. 明文对拍（vs NumPy，定点容限）；
2. 协议仿真（单进程多线程隔离内存模拟两/三方）；
3. 真实网络（NCS 双进程 socket）。
**每个 kernel 的 PR 必须附三层验证结果。**

---

## 5. 代码架构：组织、耦合与扩展性

### 5.1 分层总图与依赖规则

```
┌─────────────────────────────────────────────┐
│  api/        C++ API + pybind11             │  依赖 ops/、share/、runtime/
├─────────────────────────────────────────────┤
│  ops/        算子 kernel（MatMul/Conv/ReLU/  │  依赖 share/、runtime/；
│  /backends/  Transformer 算子）              │  后端实现放 ops/backends/<proto>/
│              （协议×算子的组合体）             │  经中性接口用 crypto/
├─────────────────────────────────────────────┤
│  runtime/    Party/Channel/MaterialPool/     │  依赖 crypto/prg（仅基础件）
│              Scheduler                       │  + registry（中性接口层）
├─────────────────────────────────────────────┤
│  share/      Additive/Boolean/A↔B/Trunc/     │  依赖 runtime/（通信）；
│              AuthenticatedShare[M4]          │  协议随机性只经 IMaterialSource
│                                              │  类型擦除获得，不碰 crypto 具体协议
├─────────────────────────────────────────────┤
│  crypto/     prg / ot / fss / he / garble    │  零上层依赖（除 registry 的
│  （协议原语层，纯算法，无业务语义）            │  纯数据类型），可独立单测
├─────────────────────────────────────────────┤
│  registry/   BackendId/MaterialTypeId/       │  纯数据类型+注册表容器，
│  （中性接口层）SecurityLevel 等纯数据类型      │  零依赖，人人可依赖
└─────────────────────────────────────────────┘
```

**依赖规则（强约束，CI 检查）**：
1. 只允许**向下依赖**：`api → ops → {share, runtime} → {crypto, registry}`；所有层都可依赖 `registry/`（纯数据类型）；
2. **后端实现（协议×算子组合体）放在 `ops/backends/<proto>/`**，不属于 `crypto/`——`crypto/` 保持纯算法库零业务语义；后端实现 include `crypto/<proto>` 头是合法的向下依赖。这消除了 v0.2 的架构矛盾（crypto 实现者注册后端需 include ops 头的反向依赖）；
3. `crypto/` 不依赖上层任何模块（仅可用 registry 的纯数据类型），可独立单测、可被未来 PSI 模块复用；
4. `share/` 内部允许依赖底层 share 类型（convert 依赖 arithmetic/boolean 定义），禁止反向；**share/ 的协议随机性（daBits/OT 相关随机性）只能经 `IMaterialSource`/MaterialPool 以类型擦除方式获得**；
5. **禁止横向依赖**：`ops/matmul` 不 include `ops/relu`；算子组合发生在 `api/` 层或用户代码；
6. 依赖方向用 include-what-you-use + 自定义脚本在 CI 中检查，violation 直接 fail。

### 5.2 模块职责（每个模块一段"宪法"，编码时不得越界）

| 模块 | 职责（做什么） | 禁止（不做什么） |
|---|---|---|
| `registry/` | BackendId、MaterialTypeId、SecurityLevel 等**纯数据类型** + 注册表容器 | 无任何逻辑/协议语义 |
| `crypto/prg` | AES-CTR、批量 PRG 展开、AES-NI/NEON 后端 | 不知道"份额"概念 |
| `crypto/ot` | IKNP/KOS/Silent OT、OT batch、raw correlate 接口 | 不知道 MatMul 是什么 |
| `crypto/fss` | DPF/DCF 的 Gen/Eval 全量/点值 | 不知道 ReLU 是什么 |
| `crypto/he` | SEAL 封装：密钥、加解密、密文×明文 matmul kernel | 不知道模型/算子 |
| `crypto/garble` | 半门 GC 的 garble/evaluate | 只提供电路原语，不组电路 |
| `share/` | 份额类型代数（加、数乘、A↔B、截断）及其协议；随机性经 MaterialPool | 不做具体算子逻辑；不 include crypto 协议头 |
| `ops/` | 算子 kernel：把算子分解为 share 代数 + backend 调用 | 不实现密码原语本体 |
| `ops/backends/` | 协议×算子组合体（IBackendKernel 的实现） | 不定义新的份额代数 |
| `runtime/` | 角色、通信、物料池（类型擦除池化/调度/计量）、两阶段调度 | 不理解物料语义（MaterialType 由注册方定义 id）；不做密码学 |
| `api/` | 用户入口、Python 绑定、模型组合胶水 | 不含协议/算法逻辑 |

### 5.3 可扩展性的四个机制（本设计核心）

**机制一：Backend 注册表（协议可插拔的根本）**
```cpp
// registry/backend.h —— 纯数据 + 注册表（零依赖，人人可用）
enum class SecurityLevel { SemiHonest, Covert, MaliciousAbort, Malicious };
struct BackendMeta {
  BackendId id;                // (算子名, 后端名)
  SecurityLevel security;      // 威胁模型声明 —— M4 调度器据此过滤
  AuthId auth_compat;          // 支持的 AuthLevel（Plain/Mac/Zk）
  CostModel cost;              // 供调度器/用户选后端
};

// ops/backends/<proto>/ 下实现（可 include crypto/<proto>）
class IBackendKernel {
public:
  virtual ~IBackendKernel() = default;
  virtual Status bind(const void* params) = 0;   // [v1.3 修订] 工厂无参契约与形状绑定的桥（类型擦除传递，bind 内完成拷贝；默认实现无参后端返回 ok）
  virtual Status offline(PartyCtx&, MaterialPool&) = 0;   // [v1.3 修订] Status（§5.5 全部用 Result）
  // 多输入 + 输入形态描述（share / 本方明文 / 公开常量）：
  virtual Result<std::vector<Share>> online(PartyCtx&, const InputArg* args, std::size_t n) = 0;  // [v1.3 修订] 返回 Result（错误通道）+ 指针计数（registry 零依赖不引 gsl；M3 评估 span）
  virtual BackendMeta meta() const = 0;
};
REGISTER_BACKEND("matmul", "he", HeMatMulBackend);   // 静态注册宏（字符串字面量不可 ## 拼接：自注册对象唯一名用 __LINE__）
```
- 新增协议后端 = `ops/backends/mymul/` 新文件 + `REGISTER_BACKEND`，不改任何现有代码（开闭原则）；
- 注册表支持运行时枚举全部后端（`list_backends("matmul")`），benchmark 框架自动遍历；
- **安全等级元数据是强制的**：M4 恶意管线组装时，调度器拒绝 SecurityLevel 不达标的后端混入（防止静默降级安全），这是 §7.4 分档验收的前置条件；
- 注册表工程约束：静态链接为主；共享库场景提供显式 `register_all_<lib>()` 入口（防链接器丢弃未引用 TU）；注册时检测名字冲突（重复 id 立即 abort 带诊断）；注册表写入加锁（并发注册安全）。

**机制二：Share 类型模板化 + 接口边界的类型擦除（算术体系可扩展）**
```cpp
// 库内部热路径（编译期分发，Plain 零开销）：
template <RingT R = Z64, AuthLevel A = Plain>   // A: Plain | Mac[M4] | Zk[M4]
class AdditiveShare { ... };

// 接口边界（IBackendKernel::online 等虚接口处）统一类型擦除：
struct Share {          // type-erased wrapper
  RingId ring;          // Z64 / Z32 / ...
  AuthId auth;          // Plain / Mac / Zk
  Payload payload;      // 连续内存
};
```
`RingT` 支持 Z64/Z32 及未来自定义环；`AuthLevel` 从 M1 起即存在于类型系统（Plain 编译路径零开销），M4 的 MAC/ZK 校验通过特化 `AuthLevel` 落地；**虚接口边界统一用 type-erased `Share`**（虚函数与模板不兼容，这是二者共存的 C++ 落地方案），库内部热路径保持模板化。`AuthLevel=Mac` 特化时进入校验语义，`MaterialPool` 的物料结构自 M1 起预留 MAC 字段。

**机制三：物料池抽象（离线策略可替换）**
```cpp
// registry/material.h —— 物料类型由注册方声明 id，runtime 不理解语义
struct MaterialHandle { MaterialTypeId type; Shape shape; Payload data; /* MAC 字段 [M4] */ };
class IMaterialSource {       // 物料从哪来：本地生成/TEE/文件/网络
public:
  virtual MaterialHandle acquire(MaterialTypeId, Shape) = 0;  // M1 同步语义；
  // 接口注释预留：预取 prefetch()、计量 stats()、并发契约（M2 演进）
};
```
M1 用 `LocalMaterialSource`（协议自产），M4 的 TEE 预处理后端 = 新增 `TeeMaterialSource`，**在线阶段代码完全不变**（Otak 思想的接口化落点）。MaterialTypeId 由各后端/协议方向 registry 注册 id，runtime 只管池化/调度/计量。

**机制四：Channel 抽象（部署形态可替换）**
```cpp
class IChannel {  // 仿真内存通道 / TCP / 未来 gRPC
public:
  virtual void send(const Buffer&) = 0;   // M1 语义：聚合批量发送
  virtual Buffer recv() = 0;              // 带长度前缀；超时策略构造时配置
  virtual void flush() = 0;               // 批量落网（M2 前为空实现）
  // 基准数据来源（§4.3 通信量指标的唯一出处）：
  virtual uint64_t bytes_sent() const = 0;
  virtual uint64_t bytes_recv() const = 0;
};
```
正确性三层验证（§4.4）直接受益：仿真器与真实网络共用全部上层代码，只换 Channel 实现；**微基准框架从 IChannel 的字节计数器直接采集在线/离线通信量**。

### 5.4 目录结构（冻结）

```
privacy_inference/
├── docs/                      # 本文档、调研报告（文档驱动）
├── legacy/                    # 老 libtorch 2PC+TEE 代码（只读存档）
├── src/
│   ├── registry/              # 纯数据类型 + 注册表（零依赖）
│   │   ├── backend.h          #   IBackendKernel 基类 + BackendMeta + 注册表
│   │   └── material.h         #   MaterialTypeId/MaterialHandle/IMaterialSource
│   ├── crypto/                # §5.2 职责（纯算法，无业务语义）
│   │   ├── prg/  ot/  fss/  he/  garble/
│   ├── share/
│   │   ├── arithmetic.h  boolean.h  convert.h  truncation.h
│   │   └── auth.h            # [M4] AuthenticatedShare/MAC（M1 占位类型）
│   ├── ops/
│   │   ├── matmul/  conv/  relu/  pool/
│   │   ├── backends/          # 协议×算子组合体（IBackendKernel 实现）
│   │   │   ├── ot/  fss/  he/  gc/  ss3pc[M4]  tee[M4]
│   │   └── transformer/       # [M3]
│   ├── runtime/
│   │   ├── party.h  channel.h  material.h  scheduler.h
│   └── api/
│       ├── scl.h              # C++ 公开 API（唯一对外头）
│       └── pybind/            # [M3]
├── benchmarks/                # §4 微基准 + 端到端基准
├── tests/                     # GoogleTest；sim/ 协议仿真器
├── examples/                  # MNIST/CIFAR/BERT 端到端
└── tools/                     # 依赖检查、依赖方向 CI 脚本、SEAL aarch64 试编译
```

### 5.5 核心接口契约（v1.0 冻结，M1 按此实现）

```cpp
// ---- runtime ----
Party make_party(Role, IChannel&, /*threads=*/16);
struct MaterialPool {                    // 类型擦除：runtime 不理解物料语义
  void put(MaterialHandle&&);
  MaterialHandle acquire(MaterialTypeId, Shape);
};

// ---- ops（用户视角；输入形态：Share / 本方明文 / 公开常量）----
SecureMatMul mm({.M=512, .K=1024, .N=512}, /*backend=*/"ot");
mm.offline(party, pool);
auto y = mm.online(party, {InputArg(x_share), InputArg(W, InputKind::LocalPlain)});
// x_share: AdditiveShare<Z64, Plain>；W 为 server 本方明文权重

// ---- 扩展示例：研究者加自己的 MatMul 后端（放 ops/backends/mymul/）----
class MyMatMul : public IBackendKernel { ... };
REGISTER_BACKEND("matmul", "mymul", MyMatMul);   // 库核心零改动
```

**错误处理**：全部用 `Result<T>`（或异常统一 `SclError`），禁止裸返回码；**线程模型**：kernel 内部可用线程池，但 `online()` 调用本身在调用线程同步完成（M1/M2 不做异步 API，M5 再评估）。**通信量计量**：微基准的通信量指标唯一来源是 `IChannel::bytes_sent()/bytes_recv()`，任何 kernel 不得自行统计。

### 5.6 编码规范（强制，CI 检查）

**完整规范见配套专章 `docs/coding-standard.md`（v1.0，与本文档同级约束力）**——涵盖：编码哲学（正确性>性能>优雅等 6 条原则）、风格（命名/include/布局）、C++20 特性白黑名单（RTTI 全禁、协程禁、异常仅 api 边界）、**MPC/密码库特有规范**（常量时间标注 SCL_CT+ct-grind/dudect 测试、SecureBuffer 强制安全擦除、随机数只用库内 PRG、SCL_WRAPAROUND 环绕标注、秘密日志禁令、协议双视角测试、错误信息侧信道约束）、错误处理（Result<T> 模式）、并发（唯一线程池、128 字节伪共享对齐）、性能（参考实现先行、online() 零堆分配）、测试三层、PR 评审清单（含安全专项）、参考库（libsodium/SEAL/libOTe/abseil 学什么，MP-SPDZ GPL 只读不抄）。

本节仅列纲领（细节以专章为准）：
- `.clang-format`/`.clang-tidy` 配置文件随仓库（专章附录 A/B），CI 强制，修改配置视同修改规范须走 §0 流程；
- 机器检查不了的规则（CT 标签配对、随机源、秘密 stdout、线程纪律、依赖方向）由 `tools/check-*.sh` CI 脚本承担；
- 每个 `crypto/` 公开函数必须有对应单测；每个 `ops/` kernel 必须有 §4.4 三层验证；
- 提交规范：`feat(ops)/fix(fss)/docs(plan)/bench(...)`，PR 模板含"文档章节依据"一栏（引用本文档 §x.y 及 coding-standard.md §x）；
- **文档-代码同步**：改接口必须同 PR 改本文档并 bump 版本。

---

## 6. 里程碑与验收（含任务分解）

| 里程碑 | 内容 | 验收标准 |
|---|---|---|
| **M1**（1~2 月） | §6.1 分解 | 明文对拍全过；MNIST 准确率差 <0.5%；LAN 端到端 <1s；微基准框架可用 |
| **M2**（+2 月） | Conv im2col、HE(BFV) MatMul、Silent OT、GC 比较、CIFAR ResNet-18 | Pika LAN/WAN 同数量级；通信量对齐 Cheetah |
| **M3**（+3 月） | Transformer 算子全套、BERT-base、pybind11 | BERT-base 分钟级；SST-2 精度差 <1% |
| **M4**（+3 月） | **3PC 后端 + malicious 安全（§7 详案）+ TEE 预处理后端** | Falcon 对标；malicious ≤3× semi-honest（按后端分别验收，见 §7.4） |
| **M5**（+2 月） | 文档/教程/开源发布 | clone 即用，Apache-2.0 |

### 6.1 M1 任务分解（进入开发即按此执行）
1. 仓库重组：`Inference/`+`training/` → `legacy/`；CMake 骨架；落地 `docs/coding-standard.md` 附录 A/B 的 `.clang-format`/`.clang-tidy` + `tools/check-*.sh` 系列 CI 脚本（CT 标签/随机源/秘密 stdout/线程纪律/依赖方向）+ `utils/result.h`/`utils/secure_wipe.h`（SecureBuffer）基础设施；建立 `docs/ct-inventory.md`（常量时间函数清单）；
2. `registry/`：BackendMeta/SecurityLevel/MaterialTypeId/注册表（含名字冲突检测与并发注册锁）；
3. `crypto/prg`：AES-CTR（先 C 参考实现 + NEON 后端），单测（NIST 向量）；
4. `runtime/`：`IChannel`（内存仿真版 + TCP 版，含字节计数器）、`Party`、`MaterialPool`（类型擦除）；
5. `share/`：`AdditiveShare<Z64, Plain>`（加/数乘/重构）、截断协议（§2.2 二选一定稿）；**定点编码/量化工具**（headroom 位策略）+ 每层误差断言测试；
6. `crypto/ot`：**Base OT（Naor–Pinkas，显式任务，配测试向量）** + IKNP 扩展；`crypto/fss`：DCF Gen/Eval（**先正确性再优化**；无公开标准测试向量，自建两方一致性测试 + 与 MP-SPDZ 交叉对拍）；
7. `ops/`：`SecureMatMul("ot")` + `SecureReLU("fss")`，走通注册表机制（含 SecurityLevel 元数据）；
8. `sim/` 仿真器 + MNIST LeNet 端到端示例 + 微基准框架（**JSON/CSV schema 在此冻结**：字段见 benchmarks/SCHEMA.md——算子、后端、形状、时延（端到端/在线/离线）、通信量（在线/离线，取自 IChannel 计数器）、SecurityLevel、精度；schema 冻结后各家输出才可比）；
9. SEAL aarch64 试编译（`tools/try-build-seal.sh`，不阻塞主线，结论写入 docs/）。

### 6.2 开发节奏（同步流）
本地 Windows 写代码 → git bundle/scp 推 NCS → NCS 编译+测试+基准 → 成熟后 bundle 拉回本地 → git push GitHub。NCS 无 GPU：160 核 CPU 并行是主战场。

### 6.3 M2 任务分解
1. `crypto/ot`：Silent OT（参照 libOTe，只学不抄；VOS/Pprf 路线），与 IKNP 对拍一致性测试；
2. `crypto/he`：SEAL 封装层（依赖 M1-9 试编译结论；失败则本项顺延、不阻塞其余项）——BFV 参数选择器、密文×明文 matmul、旋转打包；
3. `ops/backends/he/`：`SecureMatMul("he")`，注册表走通，SecurityLevel=SemiHonest；
4. `ops/conv/`：im2col + 复用 SecureMatMul；AvgPool（加法+数乘，纯 share 代数）；
5. `crypto/garble` + `ops/backends/gc/`：半门 GC、Millionaires' 比较后端、`SecureReLU("gc")`；
6. `share/convert`：A↔B（edBits 路线），补 truncation 定稿的另一路线实现（若 M1 选了概率截断则补确定性，反之亦然）——两路线均可微基准对比；
7. `examples/`：CIFAR-10 ResNet-18 端到端（权重从 legacy training 导出）；
8. `benchmarks/`：ResNet-18/50、VGG-16 全量微基准 + Pika/Cheetah 口径对比表（LAN/WAN，netem 塑形）；
9. **M1 验收项复核**：MNIST LAN <1s 若未达标，本里程碑内先修（性能债不跨里程碑）。

### 6.4 M3 任务分解
1. `ops/transformer/`：GELU（分段多项式）、Softmax（安全 exp 多项式 + Newton 除法）、LayerNorm（均值/方差 + Goldschmidt 开方）、Embedding（OT 查表）；
2. `ops/backends/poly/`：多项式后端（乘法三元组链）；
3. 算子融合：相邻线性算子融合减少 share↔密文转换（BLB 路线，先做 LayerNorm 前后的融合）；
4. `api/pybind/`：Python 绑定（NumPy tensor 风格；异常转换按 coding-standard §5.2）；
5. `examples/`：BERT-base 端到端（预训练权重 HuggingFace 导出为定点格式）；
6. `benchmarks/`：BERT-base/GPT-2 微基准 + PUMA/BOLT/BLB 对比表；
7. 恶意安全预留：各 kernel 接入 `VerifySession` 直通实现（§7.3）。

### 6.5 M4 任务分解
1. `share/auth`：`AuthLevel=Mac` 特化（SPDZ 式 global MAC 进类型系统）；
2. `ops/backends/ss3pc/`：RSS 3PC 线性层 + 3PC 比较/truncation 后端（SecurityLevel 标注）；
3. 档一（指定方恶意，Fusion 路线）：恶意 server 的一致性校验——先 `ot` MatMul 后端，再 `he`；
4. 档二（双方恶意，SMASH 路线）：ZK 一致性证明框架 + `ss3pc` MAC 校验；
5. `fss` key 验证：cut-and-choose（k 可配，默认 k=16；abort 语义三处口径一致）；
6. `crypto/tee` + `ops/backends/tee/`：TEE 预处理物料源（`TeeMaterialSource`，远程证明 + 物料签名；NCS 无 SGX 硬件则以**模拟 TEE**（同一进程内隔离模块+签名语义）先行，真硬件部署为部署文档事项）；
7. `runtime/scheduler`：全局一致性校验框架（链尾统一挑战）+ SecurityLevel 过滤（拒绝 semi-honest 后端混入恶意管线）；
8. `tests/sim/adversary/`：恶意行为注入测试全量；
9. `benchmarks/`：malicious 档 vs semi-honest 同口径对比表。

### 6.6 M5 任务分解
1. 库终名定稿（§9-1）+ 命名空间一次性迁移；
2. `api/` 文档化：Doxygen 全公开 API + 教程（quickstart / 自定义后端 / 三层验证怎么跑）；
3. Python 打包（wheel，aarch64 manylinux）；
4. CI 完善：GitHub Actions x86 全量（编译+单测+仿真+ct-grind）+ 性能回归基线；
5. Apache-2.0 许可证 + NOTICE（第三方依赖清单：SEAL/MIT、GoogleTest/BSD、gsl/…逐一核对）；
6. 发布 0.1.0 tag；对外 README（定位、与 SPU/CrypTen 的差异表、benchmark 总表）。

---

## 7. M4 恶意安全详细计划（正式交付目标，非可选项）

### 7.1 范围与分档
M4 交付**两档恶意安全**，按"性价比"排序实现：
| 档 | 威胁模型 | 路线 | 适用 |
|---|---|---|---|
| 档一 | **指定方恶意**（只防恶意 server，client 诚实） | Fusion（NDSS'23）路线：server 对其消息附 ZKPoK/一致性证明 | client 开销近零，先做 |
| 档二 | **双方恶意** | SMASH（USENIX'26）路线：ZK 一致性证明嵌入混合协议 | 全安全，开销更大 |

### 7.2 后端逐个的技术方案
| 后端 | malicious 方案 | 难度与对策 |
|---|---|---|
| `ot` MatMul | SPDZ 式 MAC（此档适用：预处理模型下 Beaver triple 带 MAC，在线校验） | 中；`AuthLevel=Mac` 特化 |
| `he` MatMul | client 解密后范围/一致性校验 + server ZKPoK | 中 |
| `fss` 非线性 | **FSS key well-formedness 验证（公认难点）**：cut-and-choose（k 份抽查）或近期 ZK-FSS 验证方案 | 高；先 cut-and-choose 保正确，研究点单列 |
| `ss3pc` | SPDZ/MASCOT 式 MAC | 低（成熟） |
| `tee` 预处理 | TEE 远程证明 + 物料签名 | 低（Attestation 即可） |

### 7.3 工程落地路径（为什么 M1 就开始准备）
- M1：`AuthLevel` 模板参数进类型系统（`share/auth.h` 占位），`MaterialPool` 的物料结构预留 MAC 字段；
- M2/M3：为每个 kernel 预留 **`VerifySession` 协议对象**（交互式验证阶段，默认实现为直通/零开销）——注意 malicious 校验是**两方交互协议**（交换 MAC 开口、一致性挑战），不是单方输出上的本地钩子，故必须以协议对象形式预留而非回调钩子；
- M4：特化 `AuthLevel=Mac/Zk`、实现各档校验协议、benchmark 增加 malicious 档（与 semi-honest 同口径对比，对齐 SMASH 的评测方式）；
- **跨 kernel 全局一致性校验框架**（恶意方在多个 kernel 间使用不一致份额是 malicious 2PC 的真正工作量）：由 `runtime/scheduler` 与 `AuthLevel` 协同管理——scheduler 收集整条 kernel 链的验证会话，统一在链尾（或检查点）执行一致性挑战。

### 7.4 M4 验收
- 档一（指定方恶意）：开销 ≤1.5× semi-honest；
- 档二（双方恶意）：`ot/ss3pc/tee` 后端 ≤3×；`fss` 后端以"功能正确 + 开销实测报告"验收（key 验证开销如实报告，不设硬指标——这是研究前沿，实测数据本身即产出）；
- **fss 档 cut-and-choose 的安全语义如实声明**：达到的是 abort-with-probability-≥1−2^−k 的安全定义（k 份抽查参数可配），不冒称完全 malicious——文档、代码注释、benchmark 输出三处口径一致；
- 安全性自检：恶意行为注入测试（仿真器中注入 deviate-from-protocol 行为，校验层必须检出）。

---

## 8. 风险与对策

| 风险 | 对策 |
|---|---|
| FSS/OT 正确性 | 仿真器先行 + MP-SPDZ 交叉对拍 + 论文测试向量 |
| 无 GPU、HE 慢 | BFV NTT 多核并行（SEAL 支持好）；不够则 M2 只保 OT 后端达标，HE 后端降级为"可用但不达标"并在基准中如实标注 |
| SEAL 在 aarch64/NCS 编译 | M1 期间先行试编译（`tools/` 下脚本），失败则 HE 延后不阻塞主线 |
| 工程量超预期 | M1 砍到最小闭环（§6.1 的 1-8 不可再砍）；Conv/Transformer 严格排后 |
| 精度损失 | s 可配 + 分层缩放 + headroom 位策略，每层误差测试断言 |
| malicious FSS 验证开销爆炸 | §7.4 已按后端分档验收；同时把"低成本 FSS 验证"列为论文级研究点而非工程承诺 |
| 文档-代码漂移 | §0 变更流程 + PR 模板"文档章节依据"栏 + CI 检查 |

---

## 9. 已决决策（v1.0 冻结，源自外部评审裁决）

| # | 决策 | 结论 | 依据 |
|---|---|---|---|
| 1 | 库名 | 暂用 SecureComputeLib，**M5 发布前必须定终名**（`scl::` 命名空间一旦发布即锁死，宜早定；候选：libscp / mpck 等短且可 grep 的专名） | 评审：现名过泛、搜索碰撞多 |
| 2 | M1 OT 先 IKNP、M2 换 Silent | **采纳**；base OT 列为显式任务（§6.1-6）；Silent OT 参照 libOTe（只学不抄，参考前先核其许可证） | 先正确后快 |
| 3 | HE 库选型 | **SEAL**（vs OpenFHE）：BFV/CKKS 密文×明文 matmul 是 SEAL 强项，Cheetah/Pika/SPU 同选；OpenFHE 偏 bootstrapping 全功能，重且慢。aarch64 以 M1 试编译实证 | 评审裁决 |
| 4 | Python API 放 M3 | **采纳**：M1/M2 接口漂移期过早 pybind 会固化不稳定 ABI | 评审裁决 |
| 5 | ops→crypto 只经接口是否过严 | **维持严格**（可替换性根本），但归属已修正：接口下沉 `registry/`、后端实现归 `ops/backends/<proto>/`、签名改多输入+形态描述（评审确认"严是对的，错的是位置和签名"） | 评审裁决 |
| 6 | fss 验证先 cut-and-choose | **采纳附条件**：验收写明 abort-with-prob≥1−2^−k 语义（§7.4 已落实）；"低成本 FSS 验证"列为研究点 | 评审裁决 |

---

## 10. 多 Agent 编排协议（持续自主开发支撑）

本章定义"一个编排者（专家 agent 或人）如何依据本文档调派子 agent 持续开发直到 M5 完成"。**编排者不写代码，只派发、验证、合并、记账。**

### 10.1 状态载体：`PROGRESS.md`（仓库根目录，编排者唯一事实源）

```markdown
# PROGRESS
- 当前里程碑: M1        # M1..M5
- 当前任务: 6.1-3       # 正在进行的任务编号（§6.x-y）
- 已完成任务: 6.1-1, 6.1-2
- 阻塞/债务: [无 | "6.1-9 SEAL试编译失败，HE 顺延（不阻塞）"]
- 上次全量验收: 日期 + 结果
- 文档版本: v1.0
```
- 每个子任务完成并过验证门后，编排者更新此文件；**新会话的编排者第一步读它**，即可无损接续；
- 阻塞/债务必须显式记录（如"SEAL 试编译失败→HE 顺延"），不允许静默跳过。

### 10.2 任务派发规则

- **派发单位 = §6.x 里编号的一项**（不可再拆给多个 agent 的原子性由任务内容决定：如 6.1-6 可拆为 Base OT/IKNP/DCF 三个子任务分别派发）；
- 派发 prompt 固定结构：①任务编号与本文档章节引用；②coding-standard.md 中直接相关的小节号（如派 crypto/prg 必附 §4.1/4.3）；③验收标准（引用 §6.x 或 §4.4）；④"完成后报告：改动文件清单、测试结果、未尽事项"；
- **并行度**：同层无依赖任务可并行（如 6.1-2 registry 与 6.1-3 prg 互不依赖可同时派发；6.1-7 依赖 6.1-2/3/4/5/6 完成，不可提前）——依赖关系按 §5.1 分层倒推：`被依赖模块未完成则等待`；
- 子 agent **无权改本文档**；发现文档问题上报编排者，由编排者走 §0 变更流程修订后重派。

### 10.3 验证门（每个任务合并前的强制检查，全过才算完成）

1. **编译门**：NCS 上 `cmake --build && ctest` 全绿（编排者亲自跑或派验证 agent）；
2. **静态门**：clang-format/tidy + `tools/check-*.sh` 全过；
3. **测试门**：按 coding-standard §8——crypto 公开函数单测齐、覆盖率达标、新协议有 sim 测试；
4. **验证三层门**（仅 ops/ kernel）：明文对拍+仿真（CI 必须附）；真实网络层可批量到里程碑验收时补；
5. **安全门**：coding-standard §9 安全自查清单（AI 生成代码全查）；
6. **文档门**：公开接口与本文档 §5.5 一致；PROGRESS.md 已更新。
**任一门失败 → 打回子 agent 修复，最多 2 轮；仍失败 → 编排者记录阻塞项，换实现路径重派或上报用户。**

### 10.4 合并与同步流程

- 子 agent 在独立 git 分支（`feat/6.1-3-prg`）工作；过全部验证门后由编排者合并到 main。**单工作区串行模式**（编排者一次只派一个子 agent 且共用工作区时）：全部门通过后编排者可直接提交 main——这是"分支+合并"的退化情形，等效合规；并行派发仅在使用隔离工作区（git worktree）时启用；
- **NCS 同步**：每完成一个任务，编排者执行 bundle 推送（§6.2 流程）并在 NCS 全量跑一次 ctest——NCS 是编译/测试/基准的**唯一权威环境**（本地 Windows 只写码不跑码）；
- 里程碑验收（§6 表格标准）在 NCS 上执行，结果记入 PROGRESS.md 与 `benchmarks/results/`。

### 10.5 编排者操作手册（NCS 命令速查）

```bash
# 代码推 NCS（本地）
git bundle create /tmp/pi.bundle main && scp /tmp/pi.bundle NCS:~/work/privacy_inference/
# NCS 上更新+跑
ssh NCS "cd ~/work/privacy_inference/repo && git pull -q ../pi.bundle main && cmake --build build -j 160 && ctest --test-dir build --output-on-failure"
# 结果拉回（NCS）
ssh NCS "cd ~/work/privacy_inference/repo && git bundle create ~/out.bundle main"
scp NCS:~/out.bundle /tmp/ && cd D:/privacy_inference && git pull /tmp/out.bundle main
# 环境：~/envs/ppml（Python）；aarch64 gcc 10.3.1；无 GPU；外网仅华为 PyPI 镜像
```

### 10.6 循环终止条件

- M5 全部任务过验证门 + §6.6 发布项完成 = 项目完成；
- 中途任何"文档未覆盖的决策"（如某协议实现细节文档没写）：子 agent 上报 → 编排者判断——小决策记入 PROGRESS.md 决策日志；架构级决策走 §0 修订文档并通知用户。

### 10.7 编排边界与风险（如实声明）

1. **验证节奏边界**：单任务验证门中的"真实网络层"与（M4）恶意注入测试允许延后至里程碑验收批量执行，但**里程碑验收时必须补齐，不得跨里程碑遗留**；
2. **TEE 硬件边界**：NCS 无 SGX/TEE 硬件，§6.5-6 以**模拟 TEE**（进程内隔离模块 + 签名语义）先行；真硬件部署为部署事项；benchmark 输出如实标注 `simulated-tee`，不冒称真硬件结果；
3. **子 agent 能力风险**：文档与验证门无法消除协议实现（FSS/OT 等）的正确性风险，只能尽早捕获——对拍、双视角测试、MP-SPDZ 交叉对拍、ct-grind、恶意注入是主要手段；**高风险任务（`crypto/fss`、`crypto/ot`）的验证门由编排者亲自在 NCS 复核，不完全信任子 agent 自报结果**。
