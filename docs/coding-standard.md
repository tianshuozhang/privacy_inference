# SecureComputeLib C++ 代码规范

**版本**：v1.0
**日期**：2026-11-30
**地位**：`docs/development-plan.md` §5.6 的配套专章，与主文档同级别约束力。冲突时以主文档（架构/接口）为准，本规范管"怎么写代码"。偏离须先改本规范再改代码。
**适用范围**：`src/`、`tests/`、`benchmarks/`、`examples/`、`tools/` 全部 C++ 代码。`legacy/` 不适用（只读存档）。

---

## 1. 总原则（编码哲学）

每条原则附"为什么"——理由均锚定真实密码库事故模式，不是风格洁癖。

### P1. 正确性 > 性能 > 优雅
**规则**：任何优化不得改变协议语义；优化 PR 必须附带正确性三层验证（§4.4）与基准数据；不确定时写慢而显然正确的版本。
**为什么**：密码库里一个 bug 不只是 crash，是安全漏洞。Lucky13、POODLE 一类事故的共同根源都是"性能优化引入了秘密相关的分支/时延"。Cheetah/Pika 论文代码普遍"能跑但不可复用"，本库定位是基础库，正确性是存在前提。

### P2. 显式优于隐式
**规则**：禁止隐式转换构造函数（单参构造加 `explicit`）；禁止运算符重载做非显然的事（`operator+` 对 share 是环加，别重载成别的）；禁止默认参数藏关键语义（如安全等级、环选择必须显式传）；`online()` 的输入形态必须用 `InputKind` 显式标注（主文档 §5.5 已冻结此签名）。
**为什么**：单人+AI 协作开发意味着代码会被"没有完整上下文的实体"读写。隐式行为是 AI 误用接口的头号来源；密码协议里把 `LocalPlain` 误当 `Share` 用就是明文泄露。

### P3. unsafe 代码集中隔离
**规则**：所有裸 `reinterpret_cast`、手写 intrinsics、汇编、`memcpy` 型类型双关、非常量时间代码，只允许出现在：
- `crypto/prg/` 的后端实现文件（文件名带 `_avx2`/`neon` 后缀）；
- `crypto/` 各子模块的 `*_impl.cpp`；
- `src/utils/` 显式命名的 `unsafe_*` 函数。
其余代码出现 `reinterpret_cast` 直接 review 打回。类型双关一律用 `std::bit_cast`（编译期合法、无 UB）。
**为什么**：SEAL/libsodium 的做法——把"需要专家盯着"的代码面积压到最小。散落全库的 unsafe 代码无法系统性审计；集中在十几个文件里，可以逐行人审 + 专项 fuzz。

### P4. 文档驱动，接口冻结即契约
**规则**：改公开接口必须同 PR 改主文档并 bump 版本（主文档 §0 变更流程）；PR 描述必须引用文档章节号。
**为什么**：接口是密码协议的"声明"。协议正确性证明对应特定签名语义，接口漂移=证明失效。

### P5. 假设攻击者能看见一切侧信道
**规则**：写任何处理秘密数据的代码时，默认分支、时延、缓存、日志、错误信息都是泄露通道。具体禁令见 §4。
**为什么**：MPC 的威胁模型里对手就是协议参与方之一——他主动测量你。这不是理论风险，是产品需求。

### P6. 先可跑的参考实现，再优化
**规则**：每个 `crypto/` 原语先写可移植 C++ 参考实现（作为正确性 oracle，永久保留），SIMD 后端逐个对拍参考实现。禁止"直接写汇编版"。
**为什么**：参考实现是测试 oracle 和交叉对拍基线（§6.1-6 FSS 无标准测试向量，靠自建两方一致性 + MP-SPDZ 对拍，没有参考实现对拍无从谈起）。

---

## 2. 风格规范

### 2.1 命名

| 实体 | 规则 | 示例 |
|---|---|---|
| 类型（class/struct/enum/alias） | `PascalCase` | `AdditiveShare`, `MaterialPool` |
| 函数/方法/自由函数 | `snake_case` | `offline()`, `eval_full()` |
| 变量（局部/成员） | `snake_case`；成员变量带 `m_` 前缀 | `m_party_id`, `num_threads` |
| 常量/enum 值 | `kPascalCase` | `kDefaultScale`, `SemiHonest` |
| 宏 | `SCREAMING_SNAKE`，必须带 `SCL_` 前缀 | `SCL_CT_SCOPE`, `SCL_DEBUG_DUMP` |
| 文件 | `snake_case`，与主要类型同名 | `material_pool.h` ↔ `MaterialPool` |
| 模板参数 | 概念约束参数 `PascalCase`；值参数 `kCamel` 或 `PascalCase` | `template <RingT R, AuthLevel A>` |
| 命名空间 | 全小写，模块路径即命名空间 | `scl::crypto::ot`, `scl::ops::backends` |
| 成员函数 getter | `snake_case`，不加 `get_` 前缀 | `bytes_sent()`（主文档已冻结此名） |

- 命名空间不增加缩进（Google 风格）。
- 顶层命名空间只有 `scl`；`tests/` 里可用 `scl::test`。
- 全局函数/变量：库内禁止非 const 全局变量（注册表自注册对象除外，见 §4.7）。

### 2.2 头文件规则

- **include guard**：统一用 `#pragma once`（单人库，无 .cpp 重名风险，简洁且无宏名碰撞问题）。
- **include 顺序**（组间空行，组内字母序，clang-format `IncludeCategories` 自动执行）：
  1. 对应主头（`foo.cpp` 首先 include `foo.h`）；
  2. C 系统头（`<stdint.h>` 等）；
  3. C++ 标准库/`gsl/`；
  4. 本库其他头（`scl/...`，相对 include）；
  5. 第三方（SEAL、GoogleTest）。
- **IWYU**：CI 跑 include-what-you-use（同时承担依赖方向检查，主文档 §5.1-6）；被 include 的每个符号都要真实使用；禁止"传递依赖侥幸"——用了 `std::vector` 就 include `<vector>`，哪怕某个传递头已经带进来了。
- **前向声明**：只用于指针/引用场景，且必须是同层或下层类型。禁止前向声明标准库类型（UB 风险）。
- 头文件必须自包含（单独编译通过）；CI 用 `tools/check-self-contained.sh`（每个头单独 `#include` 后编译一个空 TU）。
- `crypto/` 公开头禁止 include 上层任何头（只允许 `<...>`、`gsl/`、`scl/registry/`、同层 `scl/crypto/`）——依赖方向检查的硬规则。

### 2.3 布局

- **列宽 100**（clang-format 强制）。禁止折断字符串字面量与 URL 来凑列宽。
- **缩进 2 空格**，禁 Tab。
- 指针/引用符号贴类型：`const uint8_t* buf`。
- 大括号：函数换行开括文（Google 风格），单行 `if` 也必须带大括号（`AllowShortIfStatementsOnASingleLine: false`——密码库的 if 语句体将来几乎一定加代码）。
- `switch` 必须有 `default`（哪怕是 `unreachable`），每个 `case` 有 break 或注释 fallthrough；对秘密数据的 `switch` 本身就是违规（§4.1）。
- 一文件一主要类型；文件超过 ~800 行考虑拆分。

### 2.4 const / noexcept / override / final

- **const**：
  - 任何不修改对象状态的方法必须 `const`；
  - 参数：按引用传的一律 `const T&`；传出去的指针/视图看语义——秘密数据只读一律 `gsl::span<const T>`；
  - 逻辑 const（缓存计算结果）用 `mutable` + 文档说明，禁止滥用。
- **noexcept**：
  - 移动构造/移动赋值/swap/析构：必须 `noexcept`（容器性能 + 强异常安全的前提）；
  - 热路径函数尽量 `noexcept`（帮助编译器 + 明确传播契约）；
  - 禁止"假装 noexcept"（异常逃出 noexcept = std::terminate）。
- **override**：所有虚函数重写必须写 `override`（clang-tidy `modernize-use-override` 强制）；漏写=签名漂移静默 bug。
- **final**：`IBackendKernel` 的实现类标 `final`（除非文档说明要被继承）；`crypto/` 层类默认不 `final`（研究者可能继承替换）。
- **析构**：基类（`IBackendKernel`、`IChannel`、`IMaterialSource`）`virtual ~T() = default;` 公有或 protected（protected+non-virtual 用于不可多态删除的场景）。

---

## 3. C++20 特性白名单/黑名单

| 特性 | 判定 | 理由 |
|---|---|---|
| `gsl::span` / `std::span` | **允许，统一用 `gsl::span`** | 主文档 §5.3 已用 `gsl::span`。gsl 版带边界检查调试模式（对正确性极敏感的库是净收益），且同时覆盖 C++17/20 编译器。热路径接口的 span 一律带 extent 或至少 size 校验 |
| `std::string_view` | 允许（api/ 与错误信息）；**热路径禁用** | string_view 无 NUL、无所有权，日志/配置场景刚好；热路径用它容易引入悬垂+strlen 隐藏成本 |
| concepts | **允许且鼓励** | `RingT`/`AuthLevel` 模板约束是主文档机制二的核心；concept 把"环必须有什么运算"写进类型系统，比 SFINAE 显式得多（P2 原则） |
| `requires` 表达式 | 允许 | 同上 |
| 结构化绑定 | 允许（非 CT 代码） | `auto [lo, hi] = split(x)` 可读性好；**常量时间代码禁用**（§4.1，绑定可能引入秘密相关的初始化顺序分支） |
| `std::bit_cast` | **允许且强制**（替代所有 `reinterpret_cast` 类型双关） | 编译期合法、无 UB、显式 |
| `<bit>`（`std::rotr/rotl/popcount/has_single_bit`） | **允许且强制**（替代手写位运算与 `__builtin_popcount`） | ARX 密码、FSS 域分解用；标准名保证跨 NEON/AVX 可移植 |
| `if constexpr` | 允许 | `AuthLevel` 特化路径编译期分发的标准写法 |
| `constexpr`/`consteval` | 允许 | 编译期表（S-box、旋转表）用 `consteval` 构造，编译期即验证 |
| `[[no_unique_address]]` | 允许 | 空 allocator/标签类型压缩 |
| `std::byte` | 允许 | 序列化缓冲区类型安全 |
| `std::format` | 允许（非 crypto/）；`crypto/` 禁 | 格式化明文元数据可以；格式化秘密数据本身就是违规 |
| ranges | 只读算法允许；**禁 view 管道进热路径** | 编译期成本+代码生成不可预测；密码热路径要可预测的代码生成 |
| `std::atomic` 等待通知（`atomic::wait`） | M2 后再评估 | M1 线程模型不需要 |
| **协程** | **禁用（M5 前不评估）** | ① 协程帧在堆上分配，违反 online() 禁分配纪律（§7.4）；② 协程转换点破坏常量时间推理（调度点=时延抖动）；③ 主文档明确 M1/M2 不做异步 API |
| **模块** | **禁用** | 单人+AI 协作、CMake+NCS 交叉编译生态下模块收益为负；等编译器/构建生态成熟再说 |
| **异常** | **受限**：仅 `api/` 边界允许抛 `SclError`（统一异常类型，主文档 §5.5）；`crypto/`/`share/`/`ops/`/`runtime/` 全部 `Result<T>`，禁止 `throw` | ① 热路径异常=不可预测分支+栈展开开销；② 异常传播路径上的解构容易破坏"清理即擦除"顺序（§4.2）；③ 二进制体积与 -fno-exceptions 选项保留权 |
| **RTTI** | **禁用**（编译加 `-fno-rtti`）；类型擦除 `Share` 是官方唯一逃生舱 | 主文档机制二已经给出方案：虚接口边界用 type-erased struct，不需要 `dynamic_cast`/`typeid`。禁 RTTI 还消除"按类型分支"这种隐式行为（P2） |
| `std::optional`/`std::expected` | `optional` 允许；`expected` 暂不用（用 `Result<T>` 保持一致） | 全库统一一种错误类型，避免两套语义 |

**编译标志基线**（CMake 固化）：`-std=c++20 -fno-rtti -Werror -Wall -Wextra -Wconversion -Wsign-conversion -Wshadow -Wcast-align -Wpedantic`；`crypto/` 目录额外 `-fno-exceptions`。

---

## 4. MPC/密码库特有规范（本规范核心）

### 4.1 常量时间（CT）代码

**哪些函数必须常量时间**（维护 `docs/ct-inventory.md` 清单，PR 新增 CT 函数必须同步）：
- `crypto/prg`：全部（AES、CTR 模式、批量展开）；
- `crypto/fss`：`eval_*` 系列（Eval 输入含秘密）；
- `crypto/ot`：OT 扩展中被 correlator 选择位索引参与寻址的代码（IKNP 的 `T0 ^ (b<<i)` 掩码路径）；
- `share/`：截断、A↔B 转换中秘密参与分支的代码；
- 任何以 `gsl::span<const SecretT>`（秘密类型，§4.5）为输入的函数。

**标注方式**：
```cpp
// crypto/fss/dcf.h
/// SCL_CT: 输入 x 为秘密数据，本函数整体常量时间。
/// 审查要求：无秘密相关分支/内存索引/除法/短路求值；CI 用 ct-grind 跟踪。
[[clang::annotate("scl-constant-time")]]
bool dcf_eval(const DcfKey& key, uint64_t x) noexcept;
```
- 函数级：注释标签 `SCL_CT:` + `[[clang::annotate("scl-constant-time")]]`（供 ct-grind/dudect 按符号定位，clang-tidy 自定义检查可 grep 注释与实现是否成对出现）。
- 语句级豁免：CT 函数内的单行非 CT 操作（如仅依赖公开参数的 early return）用 `// SCL_CT_PUB: 此分支仅依赖公开值 key.public_bits` 注释，review 必须验证该"公开"声明。

**写法规则**：
- 秘密数据禁止：`if (secret)`、`secret ? a : b`（部分编译器会生成分支）、`switch(secret)`、`array[secret]`（缓存泄露）、`secret / k`、`secret % k`（除 `k` 是 2 的幂且用 `&` 写）、`&&`/`||` 短路、`abs(secret)`、`std::min/max(secret, ...)`（分支）。替代：掩码算术 `mask = -(uint64_t)(!!x)`（`!!` 对 0/非 0 是 CT 的）、`cmov = a ^ ((a^b) & mask)`、查表用按秘密索引的完整遍历或 bit 拆分。
- 结构化绑定、`std::clamp`、`std::sort`（比较器含秘密）在 CT 函数内禁用。

**测试**：
- CI 常规跑：`tests/ct/` 用 **ct-grind**（valgrind 全量跟踪，秘密缓冲区先 `memset` 标记，函数执行后检查无秘密相关内存访问模式）——NCS/本地 x86 跑；
- 抽样跑：**dudect**（统计时延分布固定阈值法）针对 `dcf_eval`、AES 单块；
- 新增 CT 函数的 PR 必须在 `tests/ct/` 加对应 ct-grind 用例。

### 4.2 安全擦除

**规则**：
- 密钥/份额/FSS key/Beaver triple 等秘密数据的存储类型只有两种：**栈上 `SecureBuffer<N>`（定长）或堆上 `std::vector<uint64_t, SecureZeroAllocator<uint64_t>>`**（`src/utils/secure_wipe.h` 提供）。
- `SecureZeroAllocator`：析构路径调用 `scl::secure_zero(void* p, size_t n)`——实现为 `memset` 经 `volatile` 函数指针调用（或平台 `memset_s`/`explicit_bzero`），编译器不可优化掉擦除；擦除后 `volatile_read` 一次防止死代码消除。
- **禁止**用裸 `std::vector<uint64_t>` 存秘密（析构不清零，堆上残留可被后续分配读到——进程内其他代码/崩溃 dump/swap 都是读者）。
- 禁止秘密数据经过 `std::string`（SSO 缓冲区在栈上无法统一擦除策略）。
- 协议对象（如 `FssKey`）析构函数负责调用擦除；`MaterialHandle` 的 `Payload` 一律用安全分配器。
- move 后源对象必须同样擦除（move 只是"转移所有权"，但源内存里的字节还在——`SecureBuffer` 的 move 实现里显式清零源）。

```cpp
// utils/secure_wipe.h
void secure_zero(void* p, size_t n) noexcept;  // 不可优化擦除，CT 无所谓（擦除对象本身不是秘密相关分支）
template <typename T> struct SecureZeroAllocator { ... };  // construct/destroy + deallocate 前自动清零
using SecretVec = std::vector<uint64_t, SecureZeroAllocator<uint64_t>>;
```

### 4.3 随机数

**唯一合法随机源**：`scl::crypto::prg::Prg`（AES-CTR CSPRNG）及其封装。种子来源：`/dev/urandom`（NCS Linux）/ `getrandom()`，封装在 `prg::seed_from_os()` 一处。

**禁令**（CI grep 检查 `tools/check-random.sh`，出现即 fail）：
- `rand()`, `srand()`, `random()`；
- `std::random_device`（Windows 下可能是弱实现，且语义不可控）；
- `std::mt19937` 及全家（可预测）；
- `srand(time(nullptr))` 型种子（时间不是熵）；
- C 库 `qsort`（用 `std::sort`，且排序秘密数据本身要过 CT 审查）。

**测试专用随机**：测试/基准需要可复现随机时，用显式命名的 `scl::test::TestPrg`（固定种子构造，注释标明 `// 测试专用，禁止进入 src/`——CI 检查 `tests/` 头不被 `src/` include）。

### 4.4 整数溢出/环绕语义

本库 `Z_{2^64}` 环运算**有意使用**无符号环绕；工程 bug 溢出（如索引、大小计算、定点 headroom）必须能被区分。

**规则**：
- 环运算只允许 `uint64_t`/`uint32_t` **无符号类型**（有符号溢出是 UB，且 sanitizer 报警语义混淆）。
- 有意环绕的代码块用注释标签标注：
  ```cpp
  // SCL_WRAPAROUND: Z_{2^64} 环加法，有意环绕（依据 development-plan §2.1）
  z = x + y;  // UBSan unsigned-overflow 检查在此文件关闭（见下）
  ```
- UBSan 配置：默认开 `-fsanitize=unsigned-integer-overflow`；**仅**在 `SCL_WRAPAROUND` 标注所在文件通过 `#pragma`/编译单元级关闭（`crypto/` 环代数文件在 CMake 里对这几个 TU 显式关）。这样"未标注的环绕"会被 CI 抓住——环绕要么有意（有标签），要么是 bug（报错）。
- 索引/大小/偏移计算（长度、字节数、im2col 索引）：一律用 `size_t`，且乘法前检查（`checked_mul` 工具函数，溢出返回 `Result` 错误）。**禁止**索引计算用 `uint64_t` 环语义混写。
- 定点编码：headroom 位检查（主文档 §2.2）是显式断言，每层误差测试覆盖。

### 4.5 秘密数据类型系统

- 定义 `SecretTag` 空标签类型；秘密数据的 span 用别名 `SecretSpan = gsl::span<const SecretTagged<T>>`（或至少在类型名上区分：`Share`/`DcfKey`/`BeaverTriple` vs `Plaintext`）。
- 目的：让 CT 规则（§4.1）、擦除规则（§4.2）、日志禁令（§4.6）能按类型机械检查与人工 review——"拿到什么类型就该知道适用哪套规则"。

### 4.6 日志/调试输出禁令

- **禁止**将以下内容写入任何日志/错误信息/assert 消息/`std::cout`/`std::cerr`/`printf`/`std::format` 输出：
  - 份额值、明文重构值、密钥字节、FSS key、Beaver triple、MAC 值、OT correlate、随机数种子、挑战 nonce；
  - 上述数据的 hash（可用于 oracle 攻击）。
- 允许输出：shape、party id、backend 名、字节数、时延、错误类别码。
- 调试 dump 唯一合法通道：`SCL_DEBUG_DUMP(label, secret_span)` 宏——**编译期**由 `SCL_ENABLE_SECRET_DUMP`（默认 0，且 release CMake 永远强制 0）门控。CI grep 检查：`crypto/`/`share/`/`ops/` 里出现裸 `std::cout`/`printf` 即 fail（GoogleTest 内部输出除外）。
- 崩溃时的 core dump 含秘密是已知残余风险：文档如实声明（不做 RLIMIT_CORE 之外的过度承诺）。

### 4.7 协议实现的结构性约定

- **offline/online 对称**：每个协议 kernel 必须实现 `offline(PartyCtx&, MaterialPool&)` 与 `online(PartyCtx&, span<const InputArg>)` 一对（`IBackendKernel` 接口强制）；`online()` 不得偷偷做本应离线的生成（review 检查 + MaterialPool 计量对账：`acquire` 量 = 协议声明的物料量）。
- **每协议配仿真测试**：`tests/sim/<proto>_sim_test.cc`——单进程、每方独立线程与隔离内存（`SimChannel` 内存通道，主文档 §5.3 机制四），两/三方跑完整协议后对拍明文结果。
- **双视角测试**：Gen/Eval 两方代码路径必须都被测试覆盖（如 FSS：`dcf_gen` 和 `dcf_eval` 分别有单测 + 联合一致性测试）。
- **恶意行为注入**（M4，§7.4）：仿真器支持注入 deviate-from-protocol 行为，校验层必须检出——`tests/sim/` 预留 `adversary/` 子目录。
- **注册宏**：`REGISTER_BACKEND` 只允许出现在 `ops/backends/<proto>/` 的 .cpp（非头文件）；注册对象是静态存储期自注册类型；注册表写锁由 registry 内部保证（主文档 §5.3-1）。

### 4.8 错误信息与侧信道

- 错误信息（`Result<T>` 的 message）只含**类别 + 公开上下文**：`"shape mismatch: online input M=512, expected 1024"` 合法；`"share value out of range: got 0x3f2a..."` 违规。
- MAC 校验失败/一致性挑战失败：只输出 `"verification failed (party=1, round=3)"`，**不输出**实际值与期望值（差值本身就是泄露，SPDZ 类协议的开口差是经典侧信道）。
- 错误信息不得包含内存地址（ASLR 破损诊断价值低、泄露布局信息）。
- review checklist 有专项："新增错误消息是否 echo 了秘密相关字段"。

---

## 5. 错误处理规范

### 5.1 Result<T> 使用模式

```cpp
// utils/result.h —— 全库统一
template <typename T>
class [[nodiscard]] Result {
public:
  static Result ok(T&&);
  static Result err(SclError);      // SclError { Code code; std::string msg; }
  bool is_ok() const noexcept;
  T& value();                        // !is_ok() 时 abort（见 5.3）
  SclError error() const noexcept;
  // ...
};
using Status = Result<void>;         // 无值场景
```

- **`[[nodiscard]]` 强制**：忽略 Result 是 bug（clang-tidy `modernize-*` + `-Werror=unused-result`）。
- 值解包用显式宏 `SCL_TRY(expr)` / `SCL_UNWRAP(expr)`（展开为赋值+提前 return err，模式固定、可 grep、无异常）：
  ```cpp
  Status MatMulOt::online(PartyCtx& p, gsl::span<const InputArg> in) {
    SCL_TRY(auto x, check_input_shape(in, m_shape));   // 失败 -> return err
    ...
  }
  ```
- **什么时候用 Result**：所有可预期失败（shape 不匹配、channel 断开、物料不足、参数非法、MAC 校验失败）——失败是协议运行的一部分，调用方要处理。
- **什么时候用 assert**：内部不变量（"此函数前置条件已由上层检查"）。`assert` 只在 debug 构建（`NDEBUG` 未定义）生效，release 是空操作——**绝不能**用 assert 做输入校验（release 下被编译掉=安全检查消失）。
- **panic（std::abort）**仅限：注册表名字冲突（初始化期，主文档 §5.3）、`Result::value()` 在 err 态解引用（编程错误）、MAC 校验失败后的协议 abort 路径（协议语义要求停机，且消息走 §4.8 纪律）。panic 消息不含秘密。

### 5.2 错误传播

- `crypto/` → 上层：一律 `Result`，错误码用 `SclError::Code` 枚举（`enum class`），**禁止**把底层错误细节拼进上层消息（逐层加类别前缀即可，防信息聚合侧信道）。
- `api/` 边界：`Result` → `SclError` 异常（C++ 用户）或 pybind11 的 Python 异常（M3）。这是全库唯一 throw 点。

---

## 6. 并发规范

### 6.1 线程模型

- 主文档 §5.5：kernel 内部可用线程池，`online()` 在调用线程同步完成。M1/M2 无异步 API。
- 线程池：`runtime/` 提供唯一池（`make_party` 的 threads 参数，主文档 §5.5），kernel **不得**自建线程/`std::thread`/`std::async`（CI grep 禁 `std::async`、`std::thread` 于 `crypto/`/`ops/`）。
- 并行 for 用 `runtime::par_for(n, f)` 封装（内部线程池 + 分块），禁止手写 spawn-join。
- `crypto/prg` 批量展开的并行：每个线程独立 PRG 实例（不同计数器域），**禁止**多线程共享一个 CTR 状态（计数器递增的原子化会引入分支与时延抖动，且实现易错）。

### 6.2 数据竞争

- TSan 在 CI（x86 侧）对 `tests/sim/` 全量跑（仿真器天然多线程，是竞争检测主战场）。
- 秘密缓冲区跨线程：只允许所有权转移（move/独占 span），禁止共享读写。`MaterialPool::acquire` 出去的 handle 归调用线程所有。
- `bytes_sent()/bytes_recv()` 计数器：`std::atomic<uint64_t>`，relaxed 序即可（统计量，无顺序依赖）。

### 6.3 false sharing 与对齐

- 多线程累加的每线程累加器/PRG 状态：`alignas(64)`（x86 缓存行；**注**：部分 Apple Silicon/aarch64 是 128 字节伪共享粒度，NEON 后端的热并行结构用 `alignas(128)`，用 `scl::kCachelineSize` 常量统一，按平台取值）。
- 禁止多线程写同一 `std::vector` 相邻元素段而无对齐分块（`par_for` 的分块策略内部保证块边界对齐到缓存行）。

### 6.4 内存序

- 默认 `memory_order_seq_cst`（写对容易，读对难——单人库不省这点性能）。
- 允许 relaxed 的场景：纯计数器（§6.2）。允许 acquire/release 的场景：一次性初始化/物料就绪标志，必须注释写明配对关系。
- **热路径禁 atomic**：AES-CTR 主循环、NTT 蝶形、矩阵乘内核——无共享即无 atomic；需要共享状态说明设计错了。
- 禁止双检锁手写单例；用 C++11 magic static（函数内 static 局部）。

---

## 7. 性能规范

### 7.1 benchmark 先行纪律

- **没有测量就没有优化**：声称性能改进的 PR 必须附 §4.3 微基准数据（JSON/CSV，schema 已冻结）。
- 优化流程固定三步：① 基准确认瓶颈（不是猜）；② 参考实现语义不变的前提下优化；③ 优化版 vs 参考实现对拍 + 基准前后对比贴 PR。
- 禁止"顺手优化"混入功能 PR（review 打回——基准数据无法归因）。
- 性能回归：CI 跑核心微基准（PRG、DCF、MatMul-ot 代表形状），超阈值（如 +10%）标红人工判断。

### 7.2 SIMD 抽象

- **层次**：可移植参考实现（`*_ref.cpp`，永久保留为 oracle）→ NEON 后端（`*_neon.cpp`）→ AVX2 后端（`*_avx2.cpp`）；运行时分发（构造时查 `__builtin_cpu_supports`/编译目标宏，一次决策存函数指针/模板参数，不在循环内判断）。
- **手写 intrinsics 的准入**：只允许 `crypto/prg/`、`crypto/fss/` 的 `*_neon.cpp`/`*_avx2.cpp`（P3 隔离区）；其余代码用可移植写法（`<bit>`、`std::bit_cast`、按块循环），编译器自动向量化 + 对拍验证。
- **不引入 xsimd/Eigen 依赖**：依赖矩阵已冻结（主文档 §2.3-4：CMake+SEAL+GoogleTest+pybind11）；SIMD 库的价值在通用数学，不在 AES/NTT 这种需要精确指令控制的地方，且每个传递依赖都是 aarch64 交叉编译风险（SEAL 试编译已是独立风险项，不再叠加）。
- dispatch 代码必须三平台对拍：ref vs NEON vs AVX2（x86 机器跑全部，NCS 跑 ref+NEON）。

### 7.3 内存分配

- **online() 热路径禁止堆分配**：所有缓冲在 `offline()` 或构造时预分配（`MaterialPool`/kernel 成员）；`online()` 只做计算与通信。
- 检查手段：微基准框架用 malloc hook（LD_PRELOAD 计数拦截器，`tools/`）对 online 阶段计 malloc 次数，>0 即基准报告标红。
- 大批量临时缓冲用 arena（`runtime/` 提供 `Arena`，offline 分配、online 复用、协议结束整体释放）。
- 秘密缓冲的 arena 必须走 `SecureZeroAllocator` 语义（arena 释放时整块擦除）。

### 7.4 分支预测友好

- 热循环内：错误/边界检查移到循环外（先整块校验，再进无检查内核——`crypto/` 公开函数做"外壳校验+内核无分支"分层）。
- 常见路径直写，罕见路径（错误处理）放 `[[unlikely]]`。
- CT 函数不受此节约束（§4.1 优先级高于分支预测）。
- 禁止在热循环里调用虚函数（`IChannel::send` 例外：批量语义下每批一次，非每元素；`IBackendKernel` 的虚调用在 kernel 边界一次，不在内部循环）。

---

## 8. 测试规范

### 8.1 三层结构（对应主文档 §4.4）

| 层 | 位置 | 内容 | 跑在哪 |
|---|---|---|---|
| 单元/明文对拍 | `tests/<module>/` | 每 `crypto/` 公开函数必有单测；数值对拍 NumPy 导出的向量文件（定点容差） | 每次 build（CI 必跑） |
| 协议仿真 | `tests/sim/` | 单进程多线程隔离内存，两/三方完整协议；`SimChannel` 共享上层代码 | CI 必跑 |
| 真实网络 | `tests/net/` | NCS 双进程 socket；同一测试逻辑只换 Channel | NCS 定期 + 发布前 |

### 8.2 命名

- 文件：`<module>_<unit>_test.cc`（`prg_aes_test.cc`、`fss_dcf_test.cc`）；仿真：`<proto>_sim_test.cc`（`ot_matmul_sim_test.cc`）。
- 用例名：`<被测行为>.<场景>_<预期>`——`AesCtrBlock.NistKat_Vector0`、`DcfEval.OutOfRangeInput_ConstantTime`、`SimMatMulOt.M512K1024N512_MatchesPlaintext`。

### 8.3 覆盖要求

- `crypto/`：**每公开函数**至少一个用例；PRG 用 NIST CAVP/AES 向量；Base OT 用自建测试向量（§6.1-6）；FSS：两方一致性 + MP-SPDZ 交叉对拍生成的向量文件。
- 协议：**双视角**（Gen/Eval 或 leader/follower 两侧代码路径都直接单测）+ 仿真联合测试。
- `ops/` kernel：三层验证结果贴 PR（主文档 §4.4 硬规则）。
- 覆盖率：`crypto/` 行覆盖 ≥95%（gcovr，CI 报告）；`ops/` ≥85%；不追求行数指标凑数，缺口的每行在 review 中说明。

### 8.4 property-based 测试

- 框架：自建轻量属性测试循环（`tests/pbt/`，固定种子可复现，`TestPrg` 供随机生成），不引 rapidcheck 依赖。
- 核心属性（每条都是可检查的不变式）：
  - `AdditiveShare`：任意秘密 x，两方份额和（模 2^64）== x；重构正确性；
  - `PRG`：任意种子，输出与 AES-CTR 参考一致；同种子可重放、异种子输出差均匀（卡方粗检）；
  - `DCF`：任意 key 与输入 x，`eval(0) - eval(x) == (x < bound) * delta`（两方输出差=比较结果，FSS 核心安全定义的功能面）；
  - `truncation`：截断误差有界（headroom 内）；
  - `SimChannel` 字节计数 == 序列化字节数（计量正确性，微基准数据可信的前提）。
- 每属性默认 1000 次迭代，失败时自动收缩（减半规模重跑定位）。

---

## 9. 提交 / PR / 评审清单

**提交信息**：`feat(ops)/fix(fss)/docs(plan)/bench(...)/refactor(share)/test(crypto)/chore(cmake)`，一行主题 + 正文说明"为什么"与文档依据（`docs/development-plan.md §x.y` / 本规范 §x）。

**PR 模板必填四栏**：文档章节依据、三层验证结果（ops/ 必须）、基准数据（性能相关必须）、安全自查清单。

**安全自查清单（打勾才算过）**：
- [ ] 新增代码是否处理秘密数据？若是：
  - [ ] 存储是否用 `SecureBuffer`/`SecretVec`（§4.2）？
  - [ ] 是否有秘密相关分支/索引/除法/短路（§4.1）？需要 CT 的函数是否标注+加 ct-grind 用例？
  - [ ] 新增日志/错误消息是否 echo 秘密字段（§4.6/§4.8）？
  - [ ] 秘密缓冲跨线程是否只所有权转移（§6.2）？
- [ ] 随机数是否全部来自 `scl::crypto::prg`（§4.3）？
- [ ] 环绕运算是否有 `SCL_WRAPAROUND` 标注、索引计算是否 checked（§4.4）？
- [ ] online() 是否新增了堆分配/虚调用内循环（§7.3/7.4）？
- [ ] 依赖方向是否合规（IWYU+脚本会查，但手动确认 include 的头归属层）？
- [ ] 公开接口是否变了？若变：主文档已同 PR 修订+bump 版本（P4）？
- [ ] 新 CT 函数是否登记进 `docs/ct-inventory.md`？

**AI 协作特别项**：AI 生成的大段代码必须逐段人工过本清单（不是抽查是全查）——AI 的典型错误模式恰好集中在：隐式接口误用（P2）、忘记 unsafe 隔离（P3）、测试里偷偷用 `rand()`（§4.3）。

---

## 10. 参考库与学什么

| 库 | 许可证 | 逐行学什么 | 风险提示 |
|---|---|---|---|
| **libsodium** | ISC（宽松） | 安全 API 设计（`sodium_malloc`、 misuse-resistant 接口）、常量时间纪律与官方 CT 测试方法（`sodium_utils` 的测试）、文档文化 | 无许可风险，可借鉴实现思路（仍不抄代码，保持原创性可辩护） |
| **Microsoft SEAL** | MIT | 公开 API 的稳定性管理（版本化、deprecation 流程）、backend dispatch（`zbackend` 多后端）、aarch64 支持、命名规范 | 无风险；本库 HE 层直接依赖它 |
| **libOTe** | MIT | macro/CLI 组织（`frontend` 目录的协议选择 CLI）、Silent OT 工程化、libdivide 式优化 | 无风险；Silent OT（M2）的主要参考，参考前已核 MIT |
| **abseil-cpp** | Apache-2.0 | C++ 风格基线（tips 文档即规范范本）、`flat_hash_map`、container 的 ABI/兼容纪律 | 无风险；但不整库引入（依赖矩阵冻结），只学风格 |
| **MP-SPDZ** | **GPL** | 协议规范写法（每个协议一个清晰文档化目录）、FSS/OT 交叉对拍口径 | **只读不抄**（主文档 §3.2 已定）：GPL 代码进入 Apache-2.0 仓库即污染；对拍只用其输出数据，不看实现抄逻辑的边界要在 review 中守 |
| GoogleTest | BSD-3 | 测试组织 | 直接依赖 |

**通用纪律**：任何参考先查 LICENSE；"学协议，不抄代码"（主文档 §3.2）；对拍用数据不用实现。

---

## 11. 落地配置文件

以下两文件放仓库根目录，CI 以 `--style=file` / `-p .` 使用，配置即规范的一部分——改配置=改规范，走 §0 变更流程。

（完整内容见文末附录 A/B。）

- 附录 A：`.clang-format`
- 附录 B：`.clang-tidy`

---

## 附录 A：`.clang-format`

```yaml
# SecureComputeLib .clang-format —— 基于 Google preset 微调（规范 §2）
# 修改本文件视同修改规范，须走 docs/development-plan.md §0 变更流程。
---
Language: Cpp
BasedOnStyle: Google
Standard: c++20

ColumnLimit: 100
IndentWidth: 2
TabWidth: 2
UseTab: Never
ContinuationIndentWidth: 4
AccessModifierOffset: -1
IndentCaseLabels: false
IndentPPDirectives: None

BreakBeforeBraces: Google
AllowShortIfStatementsOnASingleLine: false
AllowShortLoopsOnASingleLine: false
AllowShortFunctionsOnASingleLine: Inline
AllowShortBlocksOnASingleLine: Never
AllowShortCaseLabelsOnASingleLine: false
AllowShortLambdasOnASingleLine: Inline

PointerAlignment: Right
DerivePointerAlignment: false

SortIncludes: CaseSensitive
IncludeBlocks: Preserve
IncludeCategories:
  - Regex: '^"[a-z_]+\.h"$'
    Priority: 0
  - Regex: '^<(a|arpa|ctype|errno|fcntl|inttypes|limits|locale|math|signal|stdarg|stdbool|stdint|stdio|stdlib|string|strings|time|unistd)\.h>$'
    Priority: 1
  - Regex: '^<(gtest|gmock|seal)/'
    Priority: 4
  - Regex: '^<.*>$'
    Priority: 2
  - Regex: '^"scl/.*"$'
    Priority: 3

# 排版细节
AlignAfterOpenBracket: Align
AlignOperands: Align
BinPackArguments: true
BinPackParameters: true
AllowAllParametersOfDeclarationOnNextLine: true
KeepEmptyLinesAtTheStartOfBlocks: false
MaxEmptyLinesToKeep: 1
ReflowComments: true
PenaltyReturnTypeOnItsOwnLine: 200
SpacesBeforeTrailingComments: 2
InsertNewlineAtEOF: true
```

## 附录 B：`.clang-tidy`

```yaml
# SecureComputeLib .clang-tidy —— 规范 §2/§3/§5 的机器可检查部分
# 修改本文件视同修改规范，须走 docs/development-plan.md §0 变更流程。
Checks: >
  -*,
  bugprone-*,
  bugprone-macro-parentheses,
  -bugprone-easily-swappable-parameters,
  cert-*,
  -cert-err34-c,
  -cert-err58-cpp,
  concurrency-*,
  -concurrency-mt-unsafe,
  misc-*,
  -misc-non-private-member-variables-in-classes,
  -misc-no-recursion,
  performance-*,
  modernize-*,
  -modernize-use-trailing-return-type,
  -modernize-avoid-c-arrays,
  -modernize-use-nodiscard,
  portability-*,
  readability-*,
  -readability-magic-numbers,
  -readability-identifier-length,
  -readability-function-cognitive-complexity,
  -readability-implicit-bool-conversion,
  cppcoreguidelines-*,
  -cppcoreguidelines-avoid-magic-numbers,
  -cppcoreguidelines-non-private-member-variables-in-classes,
  -cppcoreguidelines-avoid-c-arrays,
  -cppcoreguidelines-pro-bounds-pointer-arithmetic,
  -cppcoreguidelines-pro-bounds-constant-array-index,
  -cppcoreguidelines-avoid-non-const-global-variables,
  hicpp-*-warning,
  -hicpp-vararg,
  -hicpp-no-array-decay,

# ---- 命名（规范 §2.1）----
CheckOptions:
  - key: readability-identifier-naming.NamespaceCase
    value: lower_case
  - key: readability-identifier-naming.ClassCase
    value: CamelCase
  - key: readability-identifier-naming.StructCase
    value: CamelCase
  - key: readability-identifier-naming.EnumCase
    value: CamelCase
  - key: readability-identifier-naming.EnumConstantCase
    value: CamelCase
  - key: readability-identifier-naming.EnumConstantPrefix
    value: k
  - key: readability-identifier-naming.FunctionCase
    value: lower_case
  - key: readability-identifier-naming.MethodCase
    value: lower_case
  - key: readability-identifier-naming.VariableCase
    value: lower_case
  - key: readability-identifier-naming.LocalVariableCase
    value: lower_case
  - key: readability-identifier-naming.ParameterCase
    value: lower_case
  - key: readability-identifier-naming.MemberCase
    value: lower_case
  - key: readability-identifier-naming.MemberPrefix
    value: m_
  - key: readability-identifier-naming.GlobalConstantCase
    value: CamelCase
  - key: readability-identifier-naming.GlobalConstantPrefix
    value: k
  - key: readability-identifier-naming.ConstexprVariablePrefix
    value: k
  - key: readability-identifier-naming.ConstexprVariableCase
    value: CamelCase
  - key: readability-identifier-naming.MacroDefinitionPrefix
    value: SCL_
  - key: readability-identifier-naming.TemplateParameterCase
    value: CamelCase
  - key: readability-identifier-naming.TypeTemplateParameterCase
    value: CamelCase
  - key: readability-identifier-naming.FileExtension
    value: .h/.cpp
  - key: readability-identifier-naming.ChecksTypedefs
    value: true

# ---- 附加说明（非 clang-tidy 可直接表达，由 CI 脚本/tools 承担）----
# §4.1 CT 标注与实现成对出现        -> tools/check-ct-tags.sh（grep SCL_CT: 与 annotate 配对）
# §4.3 随机源禁令                   -> tools/check-random.sh（grep rand(/random_device/mt19937）
# §4.4 未标注环绕                   -> UBSan unsigned-overflow + CMake TU 级豁免清单
# §4.6 秘密日志禁令                 -> tools/check-stdout.sh（crypto|share|ops 禁裸 cout/printf）
# §5.1 Result 忽略                  -> -Werror=unused-result（编译期）
# §6.1 线程池纪律                   -> tools/check-threads.sh（crypto|ops 禁 std::thread/std::async）
# 依赖方向（主文档 §5.1-6）         -> include-what-you-use + tools/check-deps.sh
# §2.2 头自包含                     -> tools/check-self-contained.sh
```

**维护说明**：`.clang-tidy` 的 `Checks` 全量启用在成熟期可能噪音大；M1 允许对存量告警用 `NOLINT` + 行内理由注释（`// NOLINT(performance-inefficient-string-concatenation) // 基准输出路径，非热路径`）压制，**禁止**无理由 NOLINT（CI 脚本检查 NOLINT 后必须跟注释）。

---

**规范状态**：v1.0 冻结。执行中的疑问按此顺序裁决：development-plan.md → 本规范 → Google C++ Style Guide → 评审裁决记录。
