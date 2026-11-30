# PROGRESS

- 当前里程碑: M1
- 当前任务: 6.1-8（sim 仿真器 + MNIST LeNet 端到端 + 微基准框架，进行中）
- 已完成任务: 6.1-1 ~ 6.1-7
- 阻塞/债务: [重要：DCF Gen 隐私局限（Δ 公开可恢复 α_i，仅限功能验证，M2 以标准构造 eprint 2018/707 重写）；**"ot" matmul 后端 M1 实为 Beaver triple dealer 版（M2 换 IKNP 交互式 triple 生成，接口三不变）**；MP-SPDZ 对拍降级为全遍历+PBT；NP H=AES-PRF 非 SHA；check-self-contained.sh 未实现；clang 工具链 NCS 未装；PRG/DCF ct-grind/dudect 用例 M2 tests/ct/；AVX2 后端 M2；IKNP 批量优化 M2；截断受限域泄露面 M2 edBits 对比；乘法误差断言 M2；Z32 打包 M2；CostModel 占位 1.0 待 M2 校准；relu_fss DcfKey 拷贝 M2 零拷贝]
- 上次全量验收: 2026-11-30 M1-6.1-7 干净树 3683fde NCS ctest 13/13 绿（主 agent 复核；**文档 v1.3：IBackendKernel 签名三项落地修订**）
- 文档版本: v1.3（§5.3 IBackendKernel 修订：online 返回 Result、新增 bind()、指针计数）

## 决策日志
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
