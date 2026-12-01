# src/ 构建（development-plan.md §5.4）
#
# M1-6.1-1 落 utils（result/secure_wipe）；M1-6.1-2 落 registry（backend/material）；
# crypto/share/ops/runtime/api 由后续任务（§6.1-3..7）逐个接入。
#
# crypto/ 接入时（§6.1-3 起）追加：
#   target_compile_options(scl_crypto PUBLIC -fno-exceptions)
#   （coding-standard §3：crypto/ 目录额外 -fno-exceptions）

# 库级 include 路径：src/ 为 include 根（M1-6.1-2 定稿），库内 include 与目录
# 结构一致："utils/result.h"、"registry/backend.h"……（coding-standard §2.2 的
# scl/ 前缀为未来 install 前缀，安装时映射）。依赖方向检查脚本按头文件首段
# （utils/registry/crypto/share/ops/runtime/api）识别层级归属。
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# utils：安全擦除实现（header-only 部分：result.h；secure_wipe 需要 .cpp）
add_library(scl_utils STATIC
  utils/secure_wipe.cpp)
target_include_directories(scl_utils PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_utils PUBLIC cxx_std_20)

# registry：纯数据类型 + 注册表（development-plan.md §5.3 机制一/三、§6.1-2）。
# 零上层依赖：只 include 标准库与 utils（中性基础层，任务 6.1-2 依赖决策）。
# registry 用 Result 无 throw，不额外 -fno-exceptions（coding-standard §3：
# 仅 crypto/ 强制；编译器基线见顶层 CMakeLists）。
add_library(scl_registry STATIC
  registry/backend.cpp
  registry/material.cpp)
target_link_libraries(scl_registry PUBLIC scl_utils)
target_include_directories(scl_registry PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_registry PUBLIC cxx_std_20)

# crypto/prg：AES-CTR PRG（development-plan.md §6.1-3）。
# crypto/ 目标额外 -fno-exceptions（coding-standard §3）；
# aes_neon.cpp 在 aarch64 上启用 CE（+crypto+crc 编译特性），x86 编译为空 TU。
add_library(scl_prg STATIC
  crypto/prg/aes_ref.cpp
  crypto/prg/aes_neon.cpp
  crypto/prg/prg.cpp)
target_link_libraries(scl_prg PUBLIC scl_utils)
target_include_directories(scl_prg PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_prg PUBLIC cxx_std_20)
target_compile_options(scl_prg PUBLIC -fno-exceptions)
# aarch64：ARM Cryptography Extensions（vaeseq_u8/vaesmcq_u8）。
# 编译特性（而非裸 -march）表达：仅在 aarch64 目标上启用（x86 上 aes_neon.cpp 为空）。
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
  target_compile_features(scl_prg PRIVATE cxx_std_20)
  set_source_files_properties(crypto/prg/aes_neon.cpp PROPERTIES
    COMPILE_OPTIONS "-march=armv8-a+crypto")
endif()

# runtime：角色/通信/物料池/线程池（development-plan.md §6.1-4、§5.2 职责宪章）。
# 依赖方向（§5.1 分层图）：crypto/prg（仅基础件）+ registry + utils。
# runtime 用 Result 不 throw，无 throw 代码（coding-standard §3：-fno-exceptions
# 仅 crypto/ 强制；scl_prg 的 PUBLIC -fno-exceptions 经链接传播会作用于
# runtime TU——runtime 不依赖异常但也不要求禁用（std::vector 等标准库部件
# 失败路径经 abort 而非异常的 -fno-exceptions 语义下同样成立），此处不
# 覆盖回滚：跟随 scl_prg 的一致禁用（简化传播链，异常路径本就不存在）。
add_library(scl_runtime STATIC
  runtime/channel.cpp
  runtime/material.cpp
  runtime/party.cpp
  runtime/thread_pool.cpp)
target_link_libraries(scl_runtime PUBLIC scl_prg scl_registry scl_utils)
target_include_directories(scl_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_runtime PUBLIC cxx_std_20)

# TcpChannel：POSIX socket，仅 Linux 构建（本地 Windows 不编译该 TU；
# NCS aarch64 Linux 编译——任务注记）。UNIX 且非 Apple（macOS 传散语义未验证，
# 一并排除）。
if(UNIX AND NOT APPLE AND NOT WIN32)
  target_sources(scl_runtime PRIVATE runtime/tcp_channel.cpp)
endif()

# share：份额代数 + 截断协议 + 定点量化（development-plan.md §5.2 职责宪章、
# §6.1-5）。arithmetic.h/auth.h header-only（模板 + tag 类型，无 TU）。
# 依赖方向（§5.1 分层图）：runtime（Party/IChannel/MaterialPool 通信与物料）+
# registry（MaterialTypeId/Shape 纯数据）+ utils。
# **不 include crypto/**（check-deps 规则 2：share 禁 crypto/* 全部头——含 prg
# 基础件；随机性经 MaterialPool 类型擦除获得，§5.1-4）。share 用 Result 不
# throw（coding-standard §3：-fno-exceptions 仅 crypto/ 强制；本目标无异常
# 路径，跟随 scl_runtime 一致传播链即可）。
add_library(scl_share STATIC
  share/truncation.cpp
  share/quantize.cpp
  share/triple.cpp)
target_link_libraries(scl_share PUBLIC scl_runtime scl_registry scl_fss scl_utils)
target_include_directories(scl_share PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_share PUBLIC cxx_std_20)

# crypto/ot：Base OT（Naor-Pinkas，OpenSSL BN DH）+ IKNP/KOS 扩展
# （development-plan.md §6.1-6）。
# 依赖方向（§5.1）：crypto 零上层依赖——ot 的网络收发由调用方（ops/backends、
# sim 层）经 IChannel 传缓冲，本模块 API 纯缓冲区（与 share/truncation 的
# "收 Party&" 模式的差异是依赖方向使然：share 允许依赖 runtime，crypto 不允许）。
# OpenSSL：仅 base_ot.cpp 的 DH 大数运算（Apache-2.0 兼容决策，PROGRESS 决策
# 日志；NCS 实测可用）。BN_* 集中隔离于 base_ot.cpp（coding-standard §P3）。
add_library(scl_ot STATIC
  crypto/ot/base_ot.cpp
  crypto/ot/iknp.cpp
  crypto/ot/silent_ot.cpp)
target_link_libraries(scl_ot PUBLIC scl_prg scl_utils)
target_include_directories(scl_ot PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_ot PUBLIC cxx_std_20)
target_compile_options(scl_ot PUBLIC -fno-exceptions)
find_package(OpenSSL REQUIRED)
target_link_libraries(scl_ot PUBLIC OpenSSL::Crypto)

# crypto/fss：DCF Gen/Eval（64-bit + 16-bit 全遍历测试口径；§6.1-6）。
add_library(scl_fss STATIC
  crypto/fss/dcf.cpp
  crypto/fss/dcf16.cpp)
target_link_libraries(scl_fss PUBLIC scl_prg scl_utils)
target_include_directories(scl_fss PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_fss PUBLIC cxx_std_20)
target_compile_options(scl_fss PUBLIC -fno-exceptions)

# ops：算子 kernel 壳（matmul/relu）+ 后端实现（development-plan.md §6.1-7、§5.1）。
# 依赖方向（§5.1）：壳（ops/matmul、ops/relu）include registry/share/runtime——
# 不 include crypto 任何头（check-deps 规则 1 家族；ops 壳零 crypto 接触）；
# 后端（ops/backends/ot、ops/backends/fss）include crypto/<proto> 合法
# （§5.1-2：后端实现放 ops/backends/<proto>/，include crypto 头是向下依赖）。
# 注：M1 的 ot 后端（Beaver triple 版）零 crypto 直依赖——backends 目标挂
# scl_fss（relu_fss.cpp include crypto/fss/dcf.h）；M2 的 IKNP triple source
# 接入 scl_ot。
# 静态注册（SCL_REGISTER_BACKEND）在后端 .cpp——静态链接下测试/用户目标必须
# 链接 scl_ops_backends（否则链接器丢弃未引用 TU 的自注册对象——
# scl_ops PUBLIC 传递 backends 依赖，用户只链 scl_ops 即取得全部后端注册）。
# material_gen：物料生成器（Beaver triple / ReLU 关联物料——依赖决策见各
# material_gen.h 头注：生成侧归后端层，share/ 只留纯数据契约）。
add_library(scl_ops_backends STATIC
  ops/backends/ot/matmul_ot.cpp
  ops/backends/ot/material_gen.cpp
  ops/backends/fss/relu_fss.cpp
  ops/backends/fss/material_gen.cpp)
target_link_libraries(scl_ops_backends PUBLIC scl_share scl_fss scl_runtime scl_registry scl_utils)
target_include_directories(scl_ops_backends PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_ops_backends PUBLIC cxx_std_20)

add_library(scl_ops STATIC
  ops/conv/conv.cpp
  ops/matmul/matmul.cpp
  ops/pool/pool.cpp
  ops/relu/relu.cpp)
target_link_libraries(scl_ops PUBLIC scl_ops_backends scl_share scl_runtime scl_registry scl_utils)
target_include_directories(scl_ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_ops PUBLIC cxx_std_20)
