# PROGRESS

- 当前里程碑: M1
- 当前任务: 6.1-7（ops/ matmul+relu kernel，进行中）
- 已完成任务: 6.1-1 ~ 6.1-6
- 阻塞/债务: [**重要：DCF Gen 隐私局限——Δ 公开时持钥方可逐层恢复 α_i，仅限功能验证/测试，M2 以标准构造(eprint 2018/707)重写 Gen**（网络封锁无法取原文，自推构造结构性冲突）；MP-SPDZ 对拍降级为全遍历+PBT（NCS 无 MP-SPDZ 且外网封锁）；NP H 用 AES-PRF 非 SHA（折衷记录）；check-self-contained.sh 未实现；clang 工具链 NCS 未装；PRG/DCF ct-grind/dudect 用例 M2 tests/ct/；AVX2 后端 M2；IKNP 批量优化 M2；截断受限域泄露面 M2 edBits 对比；乘法误差断言 M2；Z32 打包 M2]
- 上次全量验收: 2026-11-30 M1-6.1-6 干净树 9500a94 NCS ctest 12/12 绿（主 agent 复核；DCF 全遍历~137万次 eval）
- 文档版本: v1.2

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
