# MP-SPDZ 交叉对拍计划（第三方背书）

**状态**：计划文档（A 档批 1 任务 2 产出——MP-SPDZ 在当前环境不可得，对拍降级为可执行计划）
**依据**：dcf.h 头注"测试对拍口径（任务书 B-3 降级记录）"、PROGRESS.md 债务项

## 1. 环境实测（2026-12-04）

| 探测项 | 结果 |
|---|---|
| NCS pip（华为镜像 mirrors.tools.huawei.com）`pip download mp-spdz` | 无此包（from versions: none） |
| NCS 直连 github.com / gitee.com（HTTPS） | TCP 超时（rc=124，>15s）——外网封锁确认 |
| 本地 Windows git 协议（ssh.github.com:443 代理） | **通**——`git clone --depth 1 git@github.com:data61/MP-SPDZ.git` 成功（已实测克隆，9.1MB 源码树） |
| 本地 tar + scp → NCS | **通**——mpsdz_src.tar.gz（2.7MB）已中转至 ~/work/privacy_inference/（源码已就位） |
| NCS 构建依赖 | boost-devel/openssl-devel dnf 源有；**gmp-devel 源里无**（运行时 gmp 6.2.1 + /usr/include/gmp.h 已在——头文件在但无 -dev 包元数据，MP-SPDZ 的 configure 探测按头文件+库存在性判定，可能直接通过）；无 sudo（不尝试提权安装） |

**结论**：MP-SPDZ 源码**可得**（本地克隆 → tar → scp 中转，与 SEAL 同路线），但**在 NCS 上从源码构建 MP-SPDZ 的成本需评估**（其编译依赖：libgmp-dev、libboost-dev、libssl-dev、GNU MP 等系统包，NCS HCE 2.0 dnf 源未见——需探测；或用其 `setup-online.sh` 前的 `make` 全量构建，实测曾在受限环境失败率高）。故对拍分两档：**协议语义对拍（计划 §3，优先）**与**数值对拍（§4，构建成功后）**。

## 2. 可对拍对象（语义交集）

libsharea 与 MP-SPDZ 的协议交集（可对拍的语义关系）：

### 2.1 OT extension 的 correlate 语义（IKNP）

- libsharea：`iknp_joint_ot`（tests/ot_test.cc 1000 对批量）与 `silent_ot_joint_correlate`（raw correlate 模式）
- MP-SPDZ：`Tools/ot.hpp`（BaseOT）、`OT/NChooseOne/...`（IKNP 实现在 `OT/OTExtension/` 下：`otx.h` 等）
- **对拍关系**：同一 choice 向量 + 同一消息对下，两侧 receiver 打开的消息必须一致（OT 语义正确性）；更强的 correlate 语义对拍：libsharea 的 raw correlate x_b^i = H(i, q_i ⊕ b·s) 族与 MP-SPDZ 的 OT 输出 mask 族**不可直接对拍**（H 域分离字节 0x49 与 PRF 实现不同——这是各库私有约定）；**可对拍的是选择语义**（给定 c，m_{c_i} 恢复正确性，两侧独立实现互为 oracle）

### 2.2 Beaver 三元组关系

- libsharea：`triple_ot_test`（c0+c1 ≡ ab mod 2^64，PBT 50）+ dealer 版（share/triple.h）
- MP-SPDZ：`Protocols/Beaver.h`（三元组消费）与 `Math/protocol.hpp`
- **对拍关系**：三元组的**代数关系**（c0+c1 ≡ ab）是协议无关公开判据——MP-SPDZ 的三元组生成（SPDZ-style MACed 或 Mascot）产出的 (a,b,c) 与 libsharea 的 OT 路线产出的 (a,b,c) 满足同一关系；对拍 = 两侧各生成 N 组，分别验证关系 + 分布统计（无偏性）

### 2.3 截断语义

- libsharea：`trunc_share`（概率截断，c = x + 2^s·ρ 公开和判据）与 `deterministic_trunc_share`（edBits 路线）+ 两路线交叉对拍（convert_test，50 轮）
- MP-SPDZ：`Protocols/...` 各协议的 trunc 语义（`Math/Z2k.hpp` 的 `.div` 路径——概率截断与确定性截断两族）
- **对拍关系**：定点值域内（headroom 域），同一 x 的两种截断应与明文算术右移一致——两侧实现独立截断同一份额化 x，reveal 后对拍明文期望（容差：概率路线允许 1 LSB 偏差，确定性路线 exact）

### 2.4 不在交集（如实声明）

- DCF/DPF（FSS）：MP-SPDZ 主线无 DCF（其 FSS 支持有限）——DCF 对拍基准仍为 16-bit 全遍历 + 随机大域 PBT（既有 fss_test）
- Silent OT（LS-IKNP 线性化）：MP-SPDZ 的 silent OT 路线（libOTe 式）与 libsharea 的 A-线性扩张不同源——只可对拍**最终 OT 语义**（§2.1 口径）

## 3. 优先路线：协议语义对拍（无需构建 MP-SPDZ 全库）

**核心洞察**：OT/Beaver/截断的**语义判据**是数学关系，不依赖 MP-SPDZ 运行——MP-SPDZ 的**文献定义的测试向量与已知答案测试（KAT）**可从其源码/文档静态提取：

1. 从本地克隆 `MP-SPDZ/` 提取 IKNP 的测试向量与语义断言（`Tests/` 目录）→ scp 至 NCS → libsharea 测试消费同一向量
2. Beaver 关系判据（§2.2）两侧独立实现——libsharea 已有（triple_ot_test）；补一侧"MP-SPDZ 数据格式兼容读取器"（若值得）或仅文档记录判据等价性
3. 截断：MP-SPDZ `Math/Z2k.hpp` 的截断语义（右移 + 环绕规则）与 libsharea convert_test 的期望值对照——静态提取其语义表格入 libsharea 测试注释

## 4. 完整数值对拍（MP-SPDZ 在 NCS 构建成功后的步骤）

1. **中转**：本地 `git clone --depth 1 git@github.com:data61/MP-SPDZ.git`（已验证可克隆）→ `tar czf mpspdz.tar.gz` → scp NCS
2. **构建探测**（NCS）：`dnf list gmp-devel boost-devel openssl-devel`；缺包则记录（SEAL 先例：源码 FetchContent 中转路线）；MP-SPDZ 编译用 `make -j 32`（其 Makefile 自适应）+ `Scripts/tldr.sh` 或手动配 `CONFIG`
3. **最小对拍脚本**（建议 `tools/xcheck_mpspdz.sh`）：
   - MP-SPDZ 侧跑 `semi-party.x` / `malicious-party.x` 的 test 角本（`Programs/Tests/triple.txt` 等）
   - libsharea 侧跑对应 ctest（ot_test/triple_ot_test/convert_test）
   - 对拍输出格式：三元组关系、OT 打开正确性各自 PASS/FAIL + 语义判据文档化
4. **验收**：两侧语义判据一致 → 第三方背书达成；不一致 → 逐关系定位（先查参数域/定点格式差异——headroom/环宽/LSB 语义，再怀疑实现）

## 5. 成本/收益与建议

- 完整数值对拍的边际收益：libsharea 已有 31 项 ctest 覆盖全部上述语义判据（PBT + 全遍历）——MP-SPDZ 对拍提供的是**独立第三方实现背书**（发现"两个实现犯同一错误"的盲区概率极低，主要价值是外部可信度）
- 建议优先级：§3（静态提取，<半天）> §4（构建 + 对拍，1-2 天含 NCS 依赖探测的不确定性）——§4 在有外网的 CI 环境（GitHub Actions 已有 x86 runner，.github/workflows/ci.yml）跑更稳：CI 可直接 apt 装 MP-SPDZ 依赖 + 源码构建（无 NCS 网络封锁约束）
