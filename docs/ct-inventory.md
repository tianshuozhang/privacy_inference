# 常量时间（CT）函数清单

**依据**：`docs/coding-standard.md` §4.1（CT 代码规范）、`docs/development-plan.md` §6.1-1
**维护规则**：PR 新增 CT 函数必须同步登记本清单（coding-standard §9 安全自查清单末项）
**标注方式**：注释标签 `SCL_CT:` + `[[clang::annotate("scl-constant-time")]]` 成对出现（`tools/check-ct-tags.sh` 检查配对，完整规范见 coding-standard §4.1）
**测试要求**：每个 CT 函数在 `tests/ct/` 有对应 ct-grind 用例（NCS/x86 跑 valgrind 全量跟踪；`dcf_eval`、AES 单块另跑 dudect 抽样）

## 状态图例

- 占位：类别已定，函数待实现（M1 后续任务落地时逐个登记具体签名）
- 已登记：函数签名 + 标注 + ct-grind 用例齐备

## 清单

### crypto/prg —— 全部函数必须 CT（coding-standard §4.1）

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| AES 单块加密（参考实现） | src/crypto/prg/（待实现） | 占位 | 占位 |
| AES-CTR 批量展开 | src/crypto/prg/（待实现） | 占位 | 占位 |
| AES-NI/NEON 后端单块 | src/crypto/prg/（待实现） | 占位 | 占位 |

> 注：PRG 的密钥参与分支/查表寻址是核心 CT 面；计数器输入为公开值（计数器域按线程/实例划分，coding-standard §6.1）。

### crypto/fss —— eval_* 系列（Eval 输入含秘密）

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| dcf_eval | src/crypto/fss/（待实现） | 占位 | 占位 |
| dpf_eval | src/crypto/fss/（待实现） | 占位 | 占位 |
| eval_full（全量展开） | src/crypto/fss/（待实现） | 占位 | 占位 |

### crypto/ot —— OT 扩展掩码路径（被 correlator 选择位索引参与寻址的代码）

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| IKNP T0 ^ (b<<i) 掩码路径 | src/crypto/ot/（待实现） | 占位 | 占位 |

### share/ —— 截断、A↔B 转换中秘密参与分支的代码

| 函数 | 所在文件 | 状态 | ct-grind 用例 |
|---|---|---|---|
| truncation 协议核心 | src/share/truncation.h（待实现） | 占位 | 占位 |
| A↔B 转换（edBits/daBits 路径） | src/share/convert.h（待实现） | 占位 | 占位 |

### 通用规则（自动纳入，无需逐个登记）

- 任何以 `gsl::span<const SecretT>`（秘密类型，coding-standard §4.5）为输入的函数，无论所属模块，自动视为 CT 要求对象，登记本清单。

## 登记模板（新 CT 函数 PR 必填）

```
| <函数签名> | <文件路径> | 已登记 | tests/ct/<用例文件> |
```
