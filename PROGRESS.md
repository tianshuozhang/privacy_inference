# PROGRESS

- 当前里程碑: **项目收尾完成（2026-12-04，612f50f）——0.1.0 发布 + 发布后三批债务清偿（A/B/C×3 全闭环）+ README 终审 + 仓库整理，全部 push。33 ctest 基线**
- **发布后债务清偿总账（2026-12-03~04）**：IKNP/Silent triple 双物源+矩阵级（22e61d9/12ce5f9/83e7644）；softmax z0(n)+Goldschmidt 预缩放（77f60fd）；3PC 真拓扑+TamperChannel（0f75b1b）；AVX2+SCHEMA v1.1（afb441d/b48a8ca）；截断对比文档+CostModel 校准（f8576c9/20476d5）；bench offline 死锁修复（dbb2ea0）；DH 三方案分析+kDropFrame（ab6e3fe）；dudect CT 实测（5 对象全 PASS，三重裁决 12+ 轮固化）+ MP-SPDZ 对拍计划（源码中转就位）+ self-contained CI（发现 boolean.h 真 bug）+ Attention/MaxPool 一等化 + BERT-with-attention（ce90944）；README 终审+一次性脚本清理（612f50f）
- **M5（a401d5e）**: LICENSE Apache-2.0 + NOTICE（三方逐一核对）/ Doxygen 配置 + docs/tutorial.md 三主题教程 / GitHub Actions x86 CI / wheel 实测构建（NCS pip wheel + import OK；auditwheel 合规 debt）/ README 终版（M1-M5 全 ✅、honesty section 扩）/ v0.1.0 tag
- **M3 收尾（ad064ec）**: pybind11 绑定（NCS import/5 组单测 PASS；pybind11 3.1.0 RTTI/异常/PIC/lstdc++ 四坑实证记录）+ BERT-mini 端到端（对拍 proto≈oracle 320ms/260MB；**Goldschmidt 拒绝域发现**：合成权重 var 超精度带——sanctioned 公开预缩放解决，真实权重需重定标）+ bench_transformer/bench_bert（**softmax n=768 超域发现**：z0 按 n=8 定标需重定——M3+ debt）
- **M4 已落地**（各任务独立提交，NCS ctest 逐项递增 24→29 全绿）：
  6.5-1 MAC 认证层（2fd7361：SPDZ global MAC/check_mac 恶意双向检出实测）；
  6.5-2 RSS 3PC（121c0cc：三方 Beaver 代数；三方拓扑 debt）；
  6.5-3 fusion 档一（c4bb739：MAC 传递 Beaver + **注册表宏元数据失真修复**）；
  6.5-5 FSS cut-and-choose（ddf0fa4：abort-with-prob≥1−2^-k 语义三处一致）；
  6.5-6/7 TEE+scheduler（6546197：模拟 TEE 物料源/SecurityLevel 过滤/链尾一致性）；
  6.5-8 adversary 集（801ac3a：四层注入检出实证）
- **M4 debt**：6.5-4 档二 ZK 完整实现（研究级）/6.5-9 恶意档基准表（fusion vs ot 待 bench 扩展）/3PC 三方拓扑（runtime 双通道）/TamperChannel（M5）
- M3 第二轮（04afbf5）: ln_fused 算子融合（BLB 路线）+ LayerNorm/Embedding 对拍测试补齐 + **LayerNorm √2 增益 bug 修复**（根因：h=(3−u)/2 份额代数写成 −2·u_i 加倍预乘 → 不动点 √(2/v) 整体 √2 放大——实测 y/ref=1.4142 吻合锁定）+ 物料账单修正（trunc(s,1)×11/trunc(2s,1)×11）；干净树 ctest 23/23
- **2026-12-02 namespace 迁移落地（98a1b30）**：全库 scl→sharea（125 文件），头守卫 SHAREA_*_H_，宏/CMake 目标保留 SCL_/scl_*；NCS ctest 23/23 绿；repo 已改名 libsharea（README v2 参考 CrypTen/MP-SPDZ 模式）
- M3 第一轮: Transformer 四算子（GELU 偶函数饱和涌现+Chebyshev / Softmax Newton / LayerNorm Goldschmidt 10 轮 / Embedding 双 Beaver 行选择 m 不上信道）+ poly2 后端（7 段单项式基证明）+ VerifySession 直通；NCS 干净树 2ae4ff1 ctest 23/23 绿；数值验证 GELU 1.38e-4 / Softmax 6.1e-4
- M2 验收记录: ctest 21/21 绿（NCS aarch64 干净树 7d0105e）；DCF 性能债修复 relu n=10^6 700s→1.88s（372×，exact-match 100%）；CIFAR ResNet-18(mini) 对拍 MATCH max err=0；HE(BFV) matmul 后端全量绿；Silent OT 离线通信 O(κ) 恒定；GC/edBits/确定性截断全绿
- 已完成任务: 6.1-1 ~ 6.1-9 + M1 里程碑验收 + M2 全部（6.3-1/2-3/4/5/6/7-8/9）
- M1 验收记录: ctest 15/15 绿（NCS，含 net_test 真实 TCP loopback 1001 帧/向）；MNIST fc 链 10/10 预测一致（100%）max|logit err|=0（合成数据，真数据为债务）；微基准出表（matmul 64³ 0.35ms / 128³ 3.7ms / 512×1024×512 2.63s；relu n=10³ 0.70s → n=10⁶ 700s——DCF 参考实现为 M2 优化点；全部 exact-match 100%，scl-bench/1.0 schema）；SEAL v4.7.3 aarch64 试编译+BFV 冒烟通过
- 阻塞/债务: [重要：DCF Gen 隐私局限（研究级——eprint 2018/707 标准构造重写，网络封锁不可得）；**✅ 2026-12-03 债务批量清偿**：IKNP triple 接线（22e61d9）；A=softmax z0(n)+Goldschmidt 预缩放（77f60fd）；B=3PC 真拓扑+TamperChannel（0f75b1b）；C=Silent 直构 triple+IKNP NEON（12ce5f9，核心帧 3.67×）；**批次1=矩阵级 Silent triple+matmul-ot kernel 三物源接线**（83e7644——kernel 在线零改动，§5.3 机制三完整闭环）；README 定位强化（d57c951：三用户画像表+债务清偿数字表）；批次2=AVX2 后端+bench WAN/netem 字段（afb441d+b48a8ca）；**批次3=截断泄露面对比文档+CostModel 校准**（docs/truncation-comparison.md：概率 128× 通信低 vs 确定性低 s 位零泄露，实测 256 B vs 32768 B @ n=16/s=14；BackendMeta.cost 全后端按实测校准——comm 基线 matmul-ot 131072 B/64³、lat 基准 345 µs：gelu 22.0/1.36、softmax 25.5/0.68、layernorm 4.06/1.23、embedding 1.0/64.6、ln_fused 0.069/86.6、relu-fss 1.5/9.34、matmul-he 2048/82279（run_pair 探针实测 64³，aarch64 软 SEAL）、relu-gc 2.0/20.0、poly2 1.5/1.0、fusion 1.0/1.0（后三者协议推导待实测））；**已修复（dbb2ea0）**：bench 四驱动的 offline 顺序调用与 matmul-he offline 交互序交叉死锁（批次 3 实测暴露——he 后端从 futex 挂起变 99.8% CPU 真实计算、bench_relu 全套 RC=0 且 n=10⁶ 提速至 1.30s）；**剩余**：MNIST 真数据；MP-SPDZ 对拍；NP H=AES-PRF；check-self-contained.sh；clang 工具链；ct-grind/dudect；Z32 打包；relu_fss 零拷贝；online() malloc hook；auditwheel 合规；档二 ZK；DCF SIMD；kDropFrame 用例；Base OT DH 轻量化]
- 上次全量验收: 2026-12-03 bench offline 死锁修复（dbb2ea0——四驱动改双线程，he 后端从 futex 挂起变 99.8% CPU 真实计算、bench_relu 全套 RC=0 且 n=10⁶ 提速至 1.30s；交互协议编排铁律在 bench 域兑现）；债务台账已同步划销该项
- M2 对标差距（§3.1 如实）：Pika ResNet-50 LAN ~1s——本库 relu-fss 1.88s/n=10^6（Pika ReLU ~1.5ms，差 3 个数量级——Pika 用 HE+专用 DCF 优化+GPU 级工程）；DCF 树遍历算法级优化（SIMD 4 路批量 AES）列 M3+ 性能项
- 文档版本: v1.3（§5.3 IBackendKernel 修订：online 返回 Result、新增 bind()、指针计数）

## 决策日志
- 2026-12-01: 6.3-4 conv→matmul 横向依赖决策：经注册表运行时 lookup（无编译期横向 include——§2.2 "Conv 统一 im2col→MatMul" 与 §5.1-5 禁横向的张力如此消解）。SEAL CMake 接入定稿（HE 子 agent）：IMPORTED 指向预构建树 ~/seal-build-m1（SCL_SEAL_SRC/SCL_SEAL_BUILD 变量可配不硬编码），SEAL v4.7.3 版本冻结不随主库重编。conv 中断遗留 3 bug 修复记录：操作数错位（y=W·im2col(x) 对接）、LocalPlain W 壳内份额化（client 显式拒绝）、测试 UAF（lambda 局部 vector 悬垂）。
- 2026-12-01: 6.3-1 Silent OT 定稿：LS-IKNP（线性种子扩张，VOS 系无噪声子路线）——离线 e 帧 O(κ)=4096B 恒定（vs IKNP 线性；m=10⁴ 降 79.6×）。放弃 PCG-LPN（LPN 参数不可核对，静默安全风险）与 soft-spoken（复杂度）。**chosen 模式实验性定级**：d 帧公开后 choice 约束在公开陪集（子空间成员测试可定位结构化 choice）——choice 隐私敏感场景用 IKNP 或 raw correlate 模式；raw correlate 零在线通信（M4 TEE 物料/未来 PSI 复用口）。
- 2026-11-30: 6.1-8 完成。schema 冻结：benchmarks/SCHEMA.md v1.0（"scl-bench/1.0"——字段：算子/后端/形状/时延三段/通信量两段（IChannel 计数器双方合计口径）/SecurityLevel/精度/迭代数/环境元数据；CSV 扁平化同字段；测量口径：steady_clock 中位数、预热 1+5 迭代、dealer 物料生成不计入时延、M1 SimChannel=loopback LAN 语义）。sim.h 扩展（不重构 6.1-7 部分）：dealer_put_trunc（受限域 ρ 均匀采样）、channel0()/channel1()（基准通信量取数口）。trunc 物料生成归 sim/ dealer（share 层零 crypto：trunc 无 DCF key 关联语义，无后端生成器——与 triple/relu 的后端生成器归属差异）。fc 链 bias 并入：加法份额化（P0 +bias、P1 +0），无交互。examples/mnist_lenet 独立可执行不进 ctest（核心逻辑测试化副本 = tests/sim_test.cc，LeNet fc 链缩小型 64-32-16-8）；bench 不进 ctest（性能测试单独跑）。TU 拉入锚（静态注册表）在 mnist_lenet/bench_* 落地（sim_test 初版遗漏致"backend not bound"——NCS 实测修复）。
- 2026-11-30: development-plan.md v1.0 冻结（外部评审 9 项必改已落实）；coding-standard.md v1.0 冻结。
- 2026-11-30: M2-M5 任务分解（§6.3-6.6）与多 Agent 编排协议（§10）已补齐，具备持续自主开发条件。
- 2026-11-30: 文档升 v1.2（§10.4 串行模式等效条款 + §10.7 编排边界）；主 agent 开始按 §10 编排持续开发。
- 2026-11-30: 6.1-1 完成。SclError::Code 枚举值由子agent定 7 个（kInvalidArgument/kShapeMismatch/kChannelClosed/kMaterialShortage/kVerificationFailed/kUnsupported/kInternal），类型名 SclErrorCode；SCL_TRY 经 ErrorForwarder 隐式转换（唯一 sanctioned 隐转）；SCL_UNWRAP 为丢弃值语义；legacy pycache 移除。
- 2026-11-30: 6.1-2 完成（代码层）。include 前缀定稿：include 根 = src/，路径与目录结构一致（"utils/result.h"、"registry/backend.h"）；scl/ 前缀为未来 install 前缀（coding-standard §2.2 映射记录于此）。registry 依赖决策：零上层依赖，只 include 标准库与 utils（同属中性基础层）；check-deps.sh 落规则 5（registry 禁上层头）+ 规则 6（utils 零库内依赖），同目录自 include（registry/*、utils/*）合法。IBackendKernel::online 接口边界采用 (const InputArg*, size_t) 而非 gsl::span（registry 中性层不引 gsl，M3 统一评估迁移）。MaterialTypeId 注册语义：同名幂等重注册返回既有 id（拆分 TU 场景），空名报错；abort/checked 双入口模式与 backend 注册一致。MaterialHandle 预留 mac_placeholder 字段（机制三 [M4] MAC 认证结构锚点）。宏名 REGISTER_BACKEND 落地为 SCL_REGISTER_BACKEND（§2.1 前缀规则；文档名映射）。待 NCS 构建：registry_test 6 用例（注册/查询/冲突/list/物料 id/Shape/move/Source 接口）。

## 环境备忘
- 开发环境：NCS 服务器（aarch64, 160 核, 502G 内存, 无 GPU），ssh 别名 NCS；
- NCS 仓库：~/work/privacy_inference/repo（git bundle 同步，NCS 不能直连 GitHub）；
- NCS Python venv：~/envs/ppml；外网仅华为 PyPI 镜像可用；
- 编译/测试/基准唯一权威环境 = NCS；本地 Windows 只写码。
