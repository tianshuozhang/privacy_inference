// share/auth.h —— AuthLevel tag（development-plan.md §5.3 机制二、§7.3、§6.1-5）
//
// AuthLevel 从 M1 起即存在于类型系统（主文档 §7.3：为什么 M1 就开始准备）：
// - Plain：M1 唯一落地语义（编译路径零开销——空 tag 特化，无运行时分支）；
// - MacTag：SPDZ 式 global MAC 进类型系统的特化占位（M4 §6.5-1，
//   share/auth.h 特化 + MaterialHandle mac_placeholder 换完整认证结构）；
// - ZkTag：ZK 一致性证明档占位（M4 §7.1 档二，SMASH 路线）。
//
// 本头只放 tag 类型（M1 范围）；任何 AuthLevel!=Plain 的协议语义 = M4 任务，
// 提前使用在特化点 static_assert 拒绝（编译期失败，不留静默降级）。
#ifndef SHAREA_SHARE_AUTH_H_
#define SHAREA_SHARE_AUTH_H_

#include <type_traits>

namespace sharea {

// AuthLevel tag 值（空类型，[[no_unique_address]] 压缩进 AdditiveShare）。
struct Plain {};   // 明文份额（M1 唯一落地语义）
struct MacTag {};  // [M4] SPDZ 式 MAC 认证份额占位（development-plan §6.5-1）
struct ZkTag {};   // [M4] ZK 认证份额占位（development-plan §7.1 档二）

// AuthLevel concept（coding-standard §3 鼓励）：约束 AdditiveShare 模板参数。
template <typename A>
concept AuthLevel = std::is_same_v<A, Plain> || std::is_same_v<A, MacTag> ||
                    std::is_same_v<A, ZkTag>;

}  // namespace sharea

#endif  // SHAREA_SHARE_AUTH_H_
