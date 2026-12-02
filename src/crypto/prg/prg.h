// crypto/prg/prg.h —— AES-CTR 伪随机数生成器（development-plan.md §5.2、§6.1-3；
// coding-standard.md §4.1、§4.3、§6.1）
//
// 职责宪章（§5.2）：AES-CTR、批量 PRG 展开、后端分发——**不知道"份额"概念**。
//
// 线程模型（coding-standard §6.1，主文档 §6.1）：
// - **每线程独立 Prg 实例**（不同计数器域），禁止多线程共享一个 CTR 状态；
// - 派生入口：derive_child(domain, index)（计数器域分片——各实例流不重叠，
//   derive_child 测试断言前 64 字节不等）。
//
// 随机数规范（§4.3）：本类是全库**唯一合法随机源**；种子来自 OS 熵源，
// 封装在 seed_from_os() 一处。
//
// 后端分发（§7.2）：构造时**一次决策**（查编译目标宏），fill 经函数指针
// 走 aes_ref 或 NEON 后端；不在循环内判断。
#ifndef SHAREA_CRYPTO_PRG_PRG_H_
#define SHAREA_CRYPTO_PRG_PRG_H_

#include <cstddef>
#include <cstdint>

#include "crypto/prg/aes_ref.h"  // SCL_CT_ANNOTATE 宏在此定义
#include "utils/secure_wipe.h"

namespace sharea::crypto::prg {

// ---- 秘密类型标记（coding-standard §4.5：SecretSpan 类型系统）----
// Prg 输出是秘密数据（协议随机性），span 别名供 CT 规则按类型识别。
// 值类型保持 std::uint64_t（PRG 输出以 64-bit 字为单位消费，Z_{2^64} 环元素），
// 以别名而非包装类型标注秘密性（热路径零开销，P2/P3）。
using SecretU64 = std::uint64_t;
using SecretSpan = std::uint64_t*;  // fill 输出视图（秘密数据，调用方所有）

// CTR 批量展开后端函数指针类型（§7.2 运行时分发，一次决策）。
// 语义：以 counter 为初始计数器（大端 16 字节，SP 800-38A 标准递增），
// 对 io 前 n_blocks*16 字节做 CTR XOR（io 即明文输入也是密文输出）。
using CtrXorFn = void (*)(const Aes128RoundKeys& rk, const std::uint8_t* counter,
                          std::uint64_t n_blocks, std::uint8_t* io) noexcept;

// 运行时选定的 CTR 后端（构造 Prg 时一次决策存入实例；查询函数供测试对拍）。
CtrXorFn select_ctr_backend() noexcept;

// seed_from_os：从 OS 熵源读 16 字节种子（coding-standard §4.3 唯一封装点；
// getrandom() 优先，无则 /dev/urandom；失败 std::abort——熵源不可用是环境
// 错误而非协议可预期失败，无合法值可返回）。
SecureBuffer<std::uint8_t, kAes128KeySize> seed_from_os() noexcept;

// Prg：AES-CTR 伪随机数生成器（development-plan.md §6.1-3）。
//
// - 128-bit 种子 = AES-128 密钥（SecureBuffer 存储，析构/move 擦除）；
// - 128-bit CTR 计数器（初始值 = 种子域派生；逐块 SP 800-38A 标准递增）；
// - fill：批量展开 n 个 64-bit 字（16 字节 AES 块流 → 8 字节字打包，小端）；
// - 构造路径两条：显式种子（测试复现）/ seed_from_os（生产）。
class Prg {
public:
  // 生产构造：OS 熵源种子。
  Prg() noexcept;
  // 测试构造：显式种子（16 字节；不足 16 是编程错误——assert + abort）。
  // 实现注记：内部经"空种子展开轮密钥后立即重展开"两步（委托构造需要
  // 一个合法中间态；全零密钥的展开结果不离开本对象即被覆盖）。
  explicit Prg(const std::uint8_t seed[kAes128KeySize]) noexcept;

  Prg(const Prg&) = delete;
  Prg& operator=(const Prg&) = delete;
  Prg(Prg&&) noexcept = default;
  Prg& operator=(Prg&&) noexcept = default;

  /// SCL_CT: CTR 批量展开（coding-standard §4.1：PRG 全部函数 CT）。
  /// 输出是秘密数据；无秘密相关分支/索引（计数器公开；后端内 AES 路径 CT 标注）。
  /// out 长度必须 >= n_words，否则断言失败（内部不变量层）。
  // [[clang::annotate("scl-constant-time")]]
  SCL_CT_ANNOTATE
  void fill(std::uint64_t* out, std::size_t n_words) noexcept;

  // derive_child：计数器域分片派生子 PRG（coding-standard §6.1 每线程独立
  // 实例入口）。domain（0..2^32-1）与 index（0..2^64-1）映射到子 PRG 的初始
  // 计数器：高 64 位 = domain || 0 填充，低 64 位 = index 起点平移——不同
  // (domain,index) 流不重叠（测试断言前 64 字节不等）。
  // 子 PRG 种子 = 本实例种子（同密钥不同计数器域；域空间 2^64 块足够隔离）。
  Prg derive_child(std::uint32_t domain, std::uint64_t index) const noexcept;

  // 测试/对拍入口：暴露当前后端函数（NEON vs ref 对拍用；生产代码不消费）。
  CtrXorFn backend() const noexcept { return m_ctr; }

private:
  Prg(SecureBuffer<std::uint8_t, kAes128KeySize>&& seed,
      SecureBuffer<std::uint8_t, kAesBlockSize>&& counter, CtrXorFn ctr) noexcept;

  // 种子 = AES-128 密钥（秘密：SecureBuffer，§4.2）。
  SecureBuffer<std::uint8_t, kAes128KeySize> m_seed;
  // 展开后的轮密钥（秘密等价物）。
  Aes128RoundKeys m_rk;
  // 当前 CTR 计数器（公开值：计数器域按实例划分，§6.1）。
  SecureBuffer<std::uint8_t, kAesBlockSize> m_counter;
  // 已生成块数（fill 续流位置；公开值）。
  std::uint64_t m_blocks_used = 0;
  // 后端函数指针（构造时一次决策，§7.2）。
  CtrXorFn m_ctr;
};

}  // namespace sharea::crypto::prg

#endif  // SHAREA_CRYPTO_PRG_PRG_H_
