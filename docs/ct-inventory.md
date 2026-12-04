# 常量时间（CT）函数清单

**依据**：`docs/coding-standard.md` §4.1（CT 代码规范）、`docs/development-plan.md` §6.1-1
**维护规则**：PR 新增 CT 函数必须同步登记本清单（coding-standard §9 安全自查清单末项）
**标注方式**：注释标签 `SCL_CT:` + `[[clang::annotate("scl-constant-time")]]` 成对出现（`tools/check-ct-tags.sh` 检查配对，完整规范见 coding-standard §4.1）
**测试要求**：每个 CT 函数在 `tests/ct/` 有对应实测用例——A 档批 1 落地：NCS valgrind 3.16 无 ctgrind 插件（`--tool=ctgrind` 报 No such file or directory），降级为 dudect 简化版时延抽样（`tests/ct/dudect_test.cc`：双输入类同轮交错采集 + 类序轮换 4 轮 + Welch t 阈值 |t|≥4.5 + 效应量门 >1%（实测噪声底 ~0.3-0.6% 的校准检测极限；分支预测类 CT 泄漏典型效应量 >5%）；头注如实声明非完整 ctgrind/dudect——通过 ≠ CT 证明，是"标注+审查+反汇编核查"之外的第三道实证抽样信号）

## 状态图例

- 占位：类别已定，函数待实现（M1 后续任务落地时逐个登记具体签名）
- 已登记：函数签名 + 标注 + ct-grind 用例齐备

## 清单

### crypto/prg —— 全部函数必须 CT（coding-standard §4.1）

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| aes128_encrypt_block_ref（AES-128 单块，参考实现） | src/crypto/prg/aes_ref.cpp | 已登记（**参考实现：CT 未硬件验证，oracle 用途**；S-box 查表以密钥派生状态索引寻址，完整 CT 验证由 NEON 版承担） | tests/ct/dudect_test.cc（Prg::fill 实测；ref 后端经分发覆盖——CT 未硬件验证声明保留） |
| aes128_ctr_xor_ref（AES-CTR 多块，参考实现） | src/crypto/prg/aes_ref.cpp | 已登记（同上：参考实现 oracle 用途，CT 未硬件验证） | tests/ct/dudect_test.cc（Prg::fill 分发路径间接实测） |
| aes128_encrypt_block_neon（NEON 单块，ARM CE） | src/crypto/prg/aes_neon.cpp | 已登记（**CT 完整验证对象**：AES 轮函数由 CE 指令完成，无查表） | tests/ct/dudect_test.cc（Prg::fill 分发路径间接实测；反汇编审查补充：轮循环仅计数器比较分支，轮体全直线） |
| aes128_ctr_xor_neon（NEON CTR 多块） | src/crypto/prg/aes_neon.cpp | 已登记（CT 完整验证对象） | tests/ct/dudect_test.cc（Prg::fill 分发路径间接实测） |
| Prg::fill（CTR 批量展开，运行时分发） | src/crypto/prg/prg.cpp | 已登记（分发外壳：构造时一次决策 §7.2；秘密路径在上述后端内） | tests/ct/dudect_test.cc（**直接实测**：两段密钥流内容 4 轮类序轮换，效应量 0.38-0.49%——噪声底内未检出（<1% 检测极限）） |

> 注：PRG 的密钥参与分支/查表寻址是核心 CT 面；计数器输入为公开值（计数器域按线程/实例划分，coding-standard §6.1）。
> 参考实现（aes_ref）按 §P6 永久保留为正确性 oracle：其 S-box 查表路径的缓存侧信道面**如实声明不做硬件级 CT 验证**；生产性能路径（NEON，M2 加 AVX2）承担完整 CT 验证义务（ct-grind/dudect 用例落地时登记于本表）。

### crypto/fss —— eval_* 系列（Eval 输入含秘密）

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| dcf_eval（64-bit DCF Eval） | src/crypto/fss/dcf.cpp | 已登记（M1-6.1-6：层方向选择（raw/V_dir/c_dir/W_dir）全部掩码算术，无 if(x_i)/array[x_i]/短路——§4.1 写法规则逐条落实；**审查注意**：64-bit W 掩码必须 `0 - (uint64_t)(xi&1u)` 形式（`-(xi&1u)` 的 32 位整型提升截断 bug 曾致高 32 位泄露——已修复并有 PBT 兜底）） | tests/ct/dudect_test.cc（实测：x=0 vs x=~0 类序轮换 4 轮效应量 <0.1%——噪声底内未检出） |
| dcf_eval_words（64-bit DCF Eval 零拷贝字视图版，M2-6.3-9） | src/crypto/fss/dcf.cpp | 已登记（与 dcf_eval 同 CT 语义——逻辑完全一致，仅从 uint64_t* 读取 key words 而非 DcfKey 引用；方向选择全掩码算术，无 if(x_i)/array[x_i]/短路） | tests/ct/dudect_test.cc（实测同 dcf_eval 口径，效应量 <0.1%） |
| dcf16_eval（16-bit 全遍历测试口径） | src/crypto/fss/dcf16.cpp | 已登记（与 dcf_eval 同 CT 语义——16-bit 域版本） | tests/ct/dudect_test.cc（实测 x=0 vs x=0xFFFF，效应量 0.05-0.15%） |
| dpf_eval | src/crypto/fss/（待实现） | 占位 | 占位 |
| eval_full（全量展开） | src/crypto/fss/（待实现） | 占位 | 占位 |

### crypto/ot —— OT 扩展掩码路径（被 correlator 选择位索引参与寻址的代码）

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| iknp_receiver_base_ot_step2（receiver 列掩码：T_{*,j} ⊕ r，r 秘密） | src/crypto/ot/iknp.cpp | 已登记（M1-6.1-6：列打包/掩码列的位写入全部掩码算术，无 if(r_i)；e_frame 布局公开） | tests/ct/dudect_test.cc（经公共入口全链实测：rand vs fixed choice 4 轮 |t|<2.3 效应量 <0.7%——全 PASS） |
| iknp_sender_base_ot_step2（sender e 选择：e_{s_j}，s 秘密） | src/crypto/ot/iknp.cpp | 已登记（M1-6.1-6：sel = e0 ^ ((e0^e1)&-s_j) 掩码选择；Q 列散写按公开坐标） | tests/ct/dudect_test.cc（经公共入口全链实测：同上 4 轮） |
| iknp_sender_transfer（y 掩码：q_i ⊕ b·s，s 秘密） | src/crypto/ot/iknp.cpp | 已登记（M1-6.1-6：v_b = q ^ (s & -b) 掩码算术；b 是公开消息侧索引） | tests/ct/dudect_test.cc（经公共入口全链实测：同上 4 轮） |
| iknp_receiver_open（y_{r_i} 选择，r_i 秘密） | src/crypto/ot/iknp.cpp | 已登记（M1-6.1-6：sel = y0 ^ ((y0^y1)&-r_i) 掩码选择，无 if(r_i)） | tests/ct/dudect_test.cc（经公共入口全链实测：同上 4 轮） |
| silent_sender_base_ot_step2（sender e 选择：e_{s_j}，s 秘密；LS-IKNP） | src/crypto/ot/silent_ot.cpp | 已登记（M2-6.3-1：sel = e0 ^ ((e0^e1)&-s_j) 掩码选择；Q_base 列散写按公开坐标——payload 16B 恒定） | tests/ct/（M2） |
| silent_receiver_base_ot_step2（receiver 列掩码：T_base_{*,j} ⊕ r_base，r_base 秘密） | src/crypto/ot/silent_ot.cpp | 已登记（M2-6.3-1：col/col_masked 位写入全部掩码算术，无 if(r_base_k)；payload 对恒 16B——离线通信 O(κ) 核心） | tests/ct/（M2） |
| silent_sender_pads（关联掩码：q_i ⊕ b·s，s 秘密；raw correlate 模式） | src/crypto/ot/silent_ot.cpp | 已登记（M2-6.3-1：v_b = q ^ (s & -b) 掩码算术；q_i = A-行加权行和（A 公开分支 SCL_CT_PUB）；b 公开索引） | tests/ct/（M2） |
| silent_sender_transfer（y 掩码：q_i ⊕ b·s；b⊕d_i 公开索引，d 帧公开值） | src/crypto/ot/silent_ot.cpp | 已登记（M2-6.3-1：同 pads 掩码结构；消息侧索引 b⊕d_i 公开） | tests/ct/（M2） |
| silent_receiver_make_flip（flip 导出：d_i = c_i ⊕ r_i，r_i 秘密） | src/crypto/ot/silent_ot.cpp | 已登记（M2-6.3-1：逐位 XOR 无分支——r_i 经移位提取进算术，无 if(r_i)） | tests/ct/（M2） |
| silent_receiver_open（y_{r_i} 选择，r_i 秘密） | src/crypto/ot/silent_ot.cpp | 已登记（M2-6.3-1：sel = y0 ^ ((y0^y1)&-r_i) 掩码选择，无 if(r_i)） | tests/ct/（M2） |

> 注：NP Base OT（base_ot.cpp）无 SCL_CT 标注——公钥协议、仅离线 bootstrap 一次（非热路径），choice bit b 的分支（C^b/T^{-1}）为公钥协议非热路径的已知时延面（BN 域对象无法掩码选择），M2 Silent OT 重写时统一重构（base_ot.cpp 头注 CT 注记如实声明）。

### crypto/he —— SEAL BFV 封装（M2-6.3-2 分析豁免）

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| HeContext 全接口（keygen/from_public_only/encrypt_row/matmul_row/decrypt_row + choose_params/plan_columns 家族） | src/crypto/he/he_bfv.cpp | **经分析无秘密参与分支，豁免 SCL_CT 标注**（M2-6.3-2 审计登记）：全部分支仅作用于公开 shape/参数（K/n/值域检查、列批 plan、峰位索引——均公开元数据）；密文/明文载荷循环为直线无分支算术（memset + 打包 + 卷积式累加）。SEAL 内部（Encryptor/Evaluator/Decryptor）是第三方密码学库——BFV 运算是 NTT 域多项式代数，无秘密相关分支（密文系数不参与任何分支条件）；sk 分支不存在（sk 只进解密内积）。掩码 m_j 的 mod 采样分支于 Prg 输出（秘密）——采样本身无分支（单一 `%` 指令序列）。安全性注记：HE 密文的解密时间在明文域侧信道（密钥/密文侧为 SEAL 内部实现）是 SEAL 的实现面——本层不封装 SEAL 内部计时行为（与 core dump 风险同级的外部依赖声明） | 无（无秘密参与分支——ct-grind 不适用；SEAL 内部计时面为第三方声明项） |
| MatMulHeBackend::online/offline | src/ops/backends/he/matmul_he.cpp | **豁免**（同上语义）：分支仅于公开元数据（InputKind kind/角色 is_server/shape——SCL_CT_PUB）；载荷循环为直线环运算（SCL_WRAPAROUND 标注） | 无 |

### share/ —— 截断、A↔B 转换中秘密参与分支的代码

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| trunc_share（截断协议在线相位） | src/share/truncation.cpp | 已登记（**经分析无秘密参与分支，豁免 SCL_CT 标注**：全部分支仅作用于协议公开值 c（c = x + 2^s·ρ 互发后的公开和）、公开参数 s 与公开 party_id——SCL_CT_PUB 语义；份额载荷循环为直线无分支算术。CT 决策：不登记为 CT 要求对象——受限域 ρ 物料使 c 成为协议公开中间值，wrap 判断分支于公开值而非秘密，无侧信道面。安全性注记（c 泄露 x 低 s 位）见 truncation.h 头注，M2 edBits 路线对比时实证评估） | 无（无秘密参与分支——ct-grind 不适用，登记豁免理由备查） |
| a2b（edBits A→B 逐位提取，在线相位） | src/share/convert.cpp | 已登记（**经分析无秘密参与分支，豁免 SCL_CT 标注**：M2-6.3-6 审计）：c_i = <x> - 2^k·<b>_A 构造为直线环运算（SCL_WRAPAROUND）；c = c_0 + c_1 互发后为公开值；<x_k>_B = c_k ⊕ <b>_B 本地 XOR 直线无分支。分支仅依赖公开位索引 k/公开 c——SCL_CT_PUB 语义。CT 决策：不登记为 CT 要求对象——edBits 位提取的 c 公开后位提取无秘密分支 | 无（无秘密参与分支——ct-grind 不适用） |
| b2a（Boolean→Arithmetic 逆转换，零通信） | src/share/convert.cpp | 已登记（**豁免**，M2-6.3-6）：Z_2 ⊂ Z_{2^64}——Boolean 份额即合法加法份额（LSB 语义），B2A = Σ 2^k·<x_k>_B 本地位组装，零通信零物料。纯直线算术（移位 + 环加法），无分支。SCL_CT_PUB 语义 | 无 |
| deterministic_trunc_share（确定性截断，edBits 路线） | src/share/deterministic_truncation.cpp | 已登记（**豁免**，M2-6.3-6）：编排层——A2B + 本地算术右移 s 位 + B2A。算术右移的符号扩展分支仅依赖公开位索引 j/s（SCL_CT_PUB：j < 64-s 公开比较）。无秘密参与分支 | 无 |

### crypto/garble —— 半门 GC garble/eval（M2-6.3-5 分析豁免）

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| Garbler::garble（电路 garble，产 label + 密文行） | src/crypto/garble/half_gate.cpp | **经分析无秘密参与分支，豁免 SCL_CT 标注**（M2-6.3-5 审计登记）：garble 侧 label 选择分支于**明文真值**（garbler 知全部输入值——Gen 侧同 dcf_gen 口径）；密文行构造为直线算术（hash + XOR，无秘密相关分支）。CT 决策：不登记为 CT 要求对象——garbler 持明文输入，label/row 选择非秘密分支 | 无（无秘密参与分支——ct-grind 不适用） |
| Garbler::encode（input active label 选择） | src/crypto/garble/half_gate.cpp | **豁免**（同上语义）：label 选择分支于明文 input bit（garbler 知输入值——SCL_CT_PUB） | 无 |
| Evaluator::eval（电路求值，解密密文行） | src/crypto/garble/half_gate.cpp | **豁免**（M2-6.3-5）：row 选择分支于 evaluator 的 input bit（evaluator 知自己输入明文 bit 值——与 OT receiver open 的 r_i 公开索引同口径，SCL_CT_PUB）；row 索引 idx = (x_a<<1)\|x_b，x_a/x_b 对 evaluator 已知（active label 的 LSB = bit 值，decoding bit 约定）。**审查注意**：M4 恶意模型下若 evaluator 的 input bit 被攻击者操控，row 选择可能泄露——semi-honest 下豁免成立（M4 重新评估） | 无 |
| compare_joint / MillionaireGarbler::setup / MillionaireEvaluator::evaluate | src/crypto/garble/half_gate.cpp / millionaire.cpp | **豁免**（M2-6.3-5）：协议编排层，无新增 CT 面——分支仅于公开元数据（d/w/alpha——alpha 在简化实现中公开传，隐私局限声明见 relu_gc.h 头注） | 无 |
| ReluGcBackend::online/offline | src/ops/backends/gc/relu_gc.cpp | **豁免**（同 relu_fss 语义）：分支仅于公开元数据（InputKind kind/角色 is_p0/shape——SCL_CT_PUB）；载荷循环为直线环运算（SCL_WRAPAROUND 标注） | 无 |

### 通用规则（自动纳入，无需逐个登记）

- 任何以 `gsl::span<const SecretT>`（秘密类型，coding-standard §4.5）为输入的函数，无论所属模块，自动视为 CT 要求对象，登记本清单。

## 登记模板（新 CT 函数 PR 必填）

```
| <函数签名> | <文件路径> | 已登记 | tests/ct/<用例文件> |
```
