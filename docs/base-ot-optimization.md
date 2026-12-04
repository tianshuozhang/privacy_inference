# Base OT DH 帧轻量化：三方案分析（不实现——方案文档）

**依据**：M1 债务"Base OT DH 帧轻量化"；src/crypto/ot/base_ot.h（NP base OT）、
silent_ot.h（离线通信量节）、triple_ot_silent.h（通信量对比节）的现状帧量。

**结论先行**：推荐 **c) X25519 替代**（8× 帧降、安全等级 128-bit 语义对齐、
OpenSSL EVP 原生支持）；备选 a) 1536-bit（1.6× 帧降，OpenSSL 兼容保留同 BN 族）；
**缓行** b) Silent base OT（鸡生蛋问题未解——见 §2）。

---

## 0. 现状基线（问题定义）

| 项 | 现状 | 出处 |
|---|---|---|
| DH 域 | 2048-bit 安全素数（p = 2q+1，q 素数），QR 子群，g=4 | base_ot.h 群参数节 |
| 公钥编码 | kNpDhFieldBytes = 256 B/个（2048-bit 大端） | base_ot.h:59 |
| Base OT 对数 | κ = 128（kIknpKappa/kSilentKappa） | iknp.h:77、silent_ot.h:119 |
| **C/PK 帧** | 128 × 256 B × 2 方向 = **65,536 B = 64 KB** | iknp.h 帧 1/2、silent_ot.h 帧 1/2 |
| Silent e 帧 | 128 × 2 × 16 B = 4,096 B（恒定——M2 优化后） | silent_ot.h:68 |
| **Silent 离线全量** | C+PK 64 KB + e 4 KB + χ/check ≈ **68 KB** | silent_ot.h 通信量节 |
| triple 实测 | 双 phase 各 32 KB C/PK → **DH 帧 4×32 KB = 128 KB**（triple_ot_silent.h"DH 帧 4×32KB"；对拍实测含两 phase 各两方向合计 144 KB 口径，以源码常量 32 KB/相位为准） | triple_ot_silent.h:65 |

**问题**：DH 帧（64 KB/相位）占 Silent 离线通信的 **94%**（64/68）——
Silent OT 已把 e 帧从线性压到 4 KB 恒定，剩下的大头全部是 NP base OT 的
公钥交换。IKNP 家族（含 Silent）的公共离线开销都锚在这 64 KB 上。

---

## 1. 方案 a：降域参数（2048 → 1536/1280-bit）

**做法**：p 换 1536-bit（或 1280-bit）安全素数；kNpDhFieldBytes 256 → 192（160）B；
C/PK 帧 = 128 × 192 B × 2 = **49,152 B**（1280：40,960 B）。

| 维度 | 1536-bit | 1280-bit |
|---|---|---|
| 安全等级（NIST SP 800-57 同域）| ~112-bit | ~100-bit |
| C/PK 帧 | 49 KB（**1.33×** 降）| 41 KB（**1.6×** 降）|
| Silent 离线全量 | ~53 KB | ~45 KB |
| DH 计算 | BN_mod_exp 域缩 25%——离线一次，无感 | 同（缩 37%）|

**与 κ=128 的语义匹配性（关键分析）**：本库安全参数 κ=128 的语义锚在
**OT payload 的 128-bit 掩蔽**（AES-128 块、PRF 假设），不是 base OT 公钥
层的 128-bit。NP base OT 的 choice 隐藏是**信息论完美隐藏**（r 均匀 ⟹
PK 与 b 无关——base_ot.h 安全性注记），m_{1-b} 隐藏归约 DDH。**降域降的是
DDH 的计算强度**：112-bit（1536）意味着 base OT 输出的 16 B 掩码的
底层假设弱于后续 AES-128 掩蔽的名义强度——即"链条最弱环节"从 128 降到
112/100。对推理场景（掩码保护的是中间激活）通常可接受；但要**如实声明**：
κ=128 的文档口径与实际 112-bit 底座不一致，需头注与 CostModel 同步改。
另外 IKNP 扩展层安全性归约 correlation-robustness（AES-PRF），不依赖
base OT 域宽——降域只影响 base OT 本身。

**实现成本**：**最低**——换内置 p/g 定值（base_ot.cpp 头注"内置定值"
同模式）、kNpDhFieldBytes 改 192、帧布局常量联动；BN 路径不动（OpenSSL
BN_mod_exp 对任意域宽透明）。风险：1536/1280-bit 安全素数的可信来源
（RFC 3526 只有 1536-bit MODP——**现成标准群**，可用；1280 无 RFC 群，
要自找/自验——**不建议自生成**，选 1536）。

**结论**：便宜但有上限（1.33×），安全等级降为 112-bit 需全库口径声明。
RFC 3526 的 1536-bit 群是现成的；1280 放弃（无标准群 + 100-bit 太弱）。

---

## 2. 方案 b：OT-of-OTs / Silent base OT（Beaver-Chen 式自举）

**思路**：base OT 自身经少量"更小的 base OT"扩展产出（Boyle et al. 2018/2020
PCG 路线：silent base OT = PCG 种子交换，两方各发一个 κ-bit 种子相关对象，
经 VOS/PCG 编码后批量产出 base OT 对）。文献路线现状：

- **核心障碍（鸡生蛋）**：silent base OT 自身仍需 **2~3 对**（甚至 ~10 对）
  "base-base OT" 自举（Boyle 2019 的 semi-honest silent OT 需先做一批小
  base OT，其通信是 O(κ) 而非 O(κ·log) 但**不是零**）。即：64 KB → 数 KB
  级，但**不能归零**。
- **依赖假设升级**：VOS/PCG 路线的安全性归约到 **LPN/correlation-robustness
  增强假设族**——本库 silent_ot.h 选型节已对 PCG-LPN 路线做过评估并
  **明确放弃**（"NCS 网络封锁无法核对文献参数，参数选错是静默安全损失"）；
  该否决理由对 silent base OT 同样成立。
- **与本库 LS-IKNP 的组合问题**：本库 Silent 的 payload 方在 base OT 里
  传 T_base 列（κ×16 B，恒 4 KB e 帧）——若 base OT 也 silent 化，
  T_base 的种子（σ）需经 PCG 相关交换，LS-IKNP 的"A 矩阵公开线性扩张"
  结构要重新推导 PCG 兼容版——**实现面大、验证面大、假设面升级**，
  三重成本。
- **文献锚点**（libOTe 实证：其 Silent base OT 模式离线 ~10 KB 级）：
  相比 64 KB 是 ~6× 降——收益与方案 c（X25519，8×）同量级，但成本远高。

**结论**：**缓行**。假设族升级与本库既有否决决策冲突；6× 收益可由
方案 c 以更低成本获得。若未来 κ 升 256 且 X25519 不够用，再评估。

---

## 3. 方案 c：Curve25519（X25519）替代（推荐）

**做法**：DH 群从 F_p^QR 换 X25519（Montgomery ladder）；公钥 32 B/个；
C/PK 帧 = 128 × 32 B × 2 = **8,192 B = 8 KB**。

| 维度 | 量化 |
|---|---|
| **C/PK 帧** | 64 KB → **8 KB（8× 降）** |
| Silent 离线全量 | ~68 KB → **~12.4 KB（5.5× 降）**——DH 帧占比 94% → 65% |
| triple 双相位 DH 帧 | 4×32 KB → **4×4 KB = 16 KB** |
| 安全等级 | X25519 = **128-bit**（与 κ=128 语义精确对齐——比 2048-DH 的 112-bit 实际还要强）|
| 假设 | DDH on Curve25519（与 F_p-DDH 同标准假设族，无升级）|
| DH 计算 | X25519标量乘 ~50μs 级 vs 2048-BN ~1ms 级——**~20× 快**（离线一次，锦上添花）|

**实现成本（诚实清单）**：
1. **base_ot.cpp BN 全换 X25519**：OpenSSL EVP_PKEY / `EVP_PKEY_derive`
   （X25519，OpenSSL 1.1.1 起支持——NCS 实测 1.1.1m ✓）。改动面：
   NpSender/NpReceiver 两类的 C/PK/T 计算（4 处模指数 → 4 处标量乘），
   C 帧由 g^a 变 X25519(a, G)；PK = X25519(r, G)·X25519(b, C)（椭圆上
   两点加——**注意：EVP 只给纯 DH 两方 derive，NP 的 C^b · g^r 两点组合
   需手工点加**——Curve25519 的 Montgomery x-only 点加有标准公式
   （RFC 7748 之外需补一个点加实现），这是**唯一的新密码学代码面**，
   ~30 行 + 对拍单测）；
2. **kNpDhFieldBytes 256 → 32**：所有帧大小联动（iknp/silent_ot 的
   c_frame/pk_frame 分配——常量引用处自动跟随，无硬编码 256 依赖——
   已核：帧布局全部乘 kNpDhFieldBytes）；
3. **SecretBuffer<..., kNpDhFieldBytes>**：SecureBuffer 模板参数自动跟随；
4. **H/KDF 不变**（输入是 32 B 共享密钥字节——现 256 B 截 16 B 逻辑改为
   直接 32 B 入哈希，更干净）；
5. **测试**：ot_test 的双视角/联合/KOS 篡改路径全复用（语义不变），
   加 X25519 点加对拍组；
6. **libOTe/MOT 后端**：本库无 libOTe 集成（自实现路线），无外部联动；
   文档口径同步（base_ot.h 群参数节、silent_ot.h 通信量节数字）。

**风险与边界**：
- X25519 的 Montgomery 形式**不能验证对端公钥在子群内**（x-only，小子群
  不可检）——对 semi-honest base OT 无影响（双方诚实执行）；恶意档需
  上层 KOS 校验兜底（已有）。头注如实声明；
- NP 协议的 C/PK 都出自固定基点 G——X25519 单基点 ladder 直接适用；
- 2048-DH 群参数验证记录（base_ot.cpp 头注"生成与验证记录"）作废归档。

---

## 4. 推荐排序（主 agent 决策参考）

| 排序 | 方案 | 帧降 | 安全等级 | 实现成本 | 一句话 |
|---|---|---|---|---|---|
| **1（推荐）** | c) X25519 | **8×** | 128-bit（对齐 κ）| 中（BN→EVP + ~30 行点加）| 一步到位、假设不升级、等级还升 |
| 2（备选） | a) 1536-bit | 1.33× | 112-bit（降）| **最低**（换群参数 + 常量）| 便宜的过渡方案；RFC 3526 现成群 |
| 3（缓行） | b) Silent base OT | ~6× | 假设族升级（LPN/PCG）| **高**（新协议 + LS-IKNP 组合重推）| 与既有 PCG-LPN 否决决策冲突 |

**组合视角**：c 落地后 Silent 离线全量 ~12.4 KB，DH 帧占比仍有 65%——
届时再评估 b（silent base OT）的边际收益才有意义（当前 b 的收益被 c
完全覆盖）。a 在 c 之后无独立价值（X25519 已 8×），仅当 X25519 点加
实现受阻时作回退。

---

## 5. 已知边界（如实声明）

1. 本文档为方案分析（不实现）；帧量数字以源码常量推算（κ=128 ×
   kNpDhFieldBytes）+ triple_ot_silent.h 对比节为口径，未重跑 bench；
2. 方案 c 的"~30 行点加"估计基于 RFC 7748 Montgomery x-only 加法公式的
   已知复杂度，未计入测试/审计面（点加正确性需 PBT + 交叉对拍）；
3. 方案 b 的文献参数（silent base OT 自举对数、假设强度）因 NCS 网络封锁
   未能核对原文——与 silent_ot.h 选型节的否决理由同源，分析按保守口径；
4. libOTe 的 Silent base OT ~10 KB 数字为社区实测口径（未在本库复现）。
