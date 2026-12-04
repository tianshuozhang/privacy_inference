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

# PIC：M3-6.4-4 pybind 模块（api/，MODULE 共享对象）链接 scl_* 静态库——
# 共享对象内全部代码必须位置无关（NCS 实测：非 PIC 归档成员的
# R_AARCH64_ADR_PREL_PG_HI21 重定位链接期报错）。整 src/ 子目录统一
# POSITION_INDEPENDENT_CODE（可执行目标链接 PIC 归档不受影响——既有
# ctest 语义不变；代码体积/性能微差，报告声明）。
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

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
# aes_neon.cpp 在 aarch64 上启用 CE（+crypto+crc 编译特性），x86 编译为空 TU；
# aes_avx2.cpp 在 x86_64 AES-NI 可用时启用（-maes；aarch64/无 AES-NI 编译为空 TU）。
add_library(scl_prg STATIC
  crypto/prg/aes_ref.cpp
  crypto/prg/aes_avx2.cpp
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
# x86_64：AES-NI（_mm_aesenc_si128）。check_x86_feature(AES) 探测工具链支持
# （不支持 -maes 的工具链上 aes_avx2.cpp 编译为空 TU，回落参考实现）；
# 仅 per-source 传 -maes（aes_avx2.cpp 内部 __AES__ 门控）——不全局改 -march，
# 其余 TU 的目标基线不动（aarch64 交叉编译路径不受影响：CMAKE_SYSTEM_PROCESSOR
# 不匹配，探测不运行）。
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "-maes")
  check_cxx_source_compiles("
    #include <wmmintrin.h>
    int main() { __m128i s = _mm_setzero_si128(); s = _mm_aesenc_si128(s, s); return 0; }
  " SCL_X86_HAVE_AESNI)
  unset(CMAKE_REQUIRED_FLAGS)
  if(SCL_X86_HAVE_AESNI)
    set_source_files_properties(crypto/prg/aes_avx2.cpp PROPERTIES
      COMPILE_OPTIONS "-maes")
  endif()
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
  runtime/thread_pool.cpp
  runtime/scheduler.cpp)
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
  share/triple.cpp
  share/convert.cpp
  share/deterministic_truncation.cpp
  share/mac.cpp
  share/rss.cpp)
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
  crypto/fss/dcf16.cpp
  crypto/fss/verify.cpp)
target_link_libraries(scl_fss PUBLIC scl_prg scl_utils)
target_include_directories(scl_fss PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_fss PUBLIC cxx_std_20)
target_compile_options(scl_fss PUBLIC -fno-exceptions)

# crypto/garble：半门 GC（Half-Gate Garbling）+ Millionaires'（§6.3-5）。
# 依赖方向（§5.1）：crypto 零上层依赖——纯缓冲区 API（同 iknp/dcf）。
# 随机只用 Prg；秘密 SecureBuffer/SecretVec；-fno-exceptions（crypto/ 强制）。
add_library(scl_garble STATIC
  crypto/garble/half_gate.cpp
  crypto/garble/millionaire.cpp)
target_link_libraries(scl_garble PUBLIC scl_prg scl_utils)
target_include_directories(scl_garble PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_garble PUBLIC cxx_std_20)
target_compile_options(scl_garble PUBLIC -fno-exceptions)

# crypto/he：SEAL BFV 封装（development-plan.md §6.3-2、§2.3 "HE 封装 SEAL"；
# 依赖 M1-9 试编译结论 docs/seal-trybuild-m1.md）。
# ============ SEAL 接入方案（M2-6.3-2 定稿：IMPORTED 指向既有构建树） ============
# 备选对比：a) IMPORTED 目标指向预编译 ~/seal-build-m1（零重编译——一次配置
# 后每次构建省 SEAL 全量编译分钟级开销）；b) add_subdirectory(SCL_SEAL_SRC)
# 每次全量重编 SEAL（含依赖）。选 a：SEAL v4.7.3 是版本冻结第三方（M1-9
# 试编译实证），不应随主库迭代重编；实现量与构建时长双优。
# 路径经 CMake 变量可配（不硬编码家目录）：SCL_SEAL_SRC（源码 include）+
# SCL_SEAL_BUILD（构建树：libseal.a + 生成头 config.h + 依赖 libz/libzstd）。
# include 双路径（M1-9 记录）：源码头 + 构建树生成头。
# zlib/zstd 链接传导：SEAL 静态库引用 zstd/zlib 符号——构建树内
# SEAL_BUILD_DEPS=ON 产物 libz.a/libzstd.a 直链 + pthread（链接参数
# -lseal -lzstd -lz -pthread 的完整传导）。
set(SCL_SEAL_SRC "$ENV{HOME}/seal-src" CACHE PATH "SEAL source dir (seal-trybuild-m1.md)")
set(SCL_SEAL_BUILD "$ENV{HOME}/seal-build-m1" CACHE PATH "SEAL prebuilt build dir")
if(NOT EXISTS "${SCL_SEAL_BUILD}/lib/libseal.a")
  message(FATAL_ERROR
    "scl_he: prebuilt SEAL not found at ${SCL_SEAL_BUILD}/lib/libseal.a "
    "(build per docs/seal-trybuild-m1.md, or pass -DSCL_SEAL_BUILD=...)")
endif()
add_library(scl_seal IMPORTED STATIC IMPORTED_GLOBAL)
set_target_properties(scl_seal PROPERTIES
  IMPORTED_LOCATION "${SCL_SEAL_BUILD}/lib/libseal.a"
  INTERFACE_INCLUDE_DIRECTORIES
    "${SCL_SEAL_SRC}/native/src;${SCL_SEAL_BUILD}/native/src")
target_link_libraries(scl_seal INTERFACE
  "${SCL_SEAL_BUILD}/lib/libzstd.a"
  "${SCL_SEAL_BUILD}/lib/libz.a"
  pthread)

add_library(scl_he STATIC
  crypto/he/he_bfv.cpp)
target_link_libraries(scl_he PUBLIC scl_utils scl_seal)
target_include_directories(scl_he PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_he PUBLIC cxx_std_20)
# 异常边界（coding-standard §3 的 SEAL 例外——he_bfv.h 头注"异常边界"节）：
# SEAL 头的内联函数本身用 throw（seal/util/common.h 等）——含 <seal/seal.h>
# 的 TU 无法在 -fno-exceptions 下编译（NCS 实测）。本目标及其消费 TU
# （scl_ops_backends 的 matmul_he.cpp——he_bfv.h 传递）启用异常编译；
# **SEAL 异常不穿越 crypto/he 边界**（he_bfv.cpp 全 SEAL 调用 try/catch
# 收口转 Result）；本目标自身代码无 throw。
set_source_files_properties(crypto/he/he_bfv.cpp PROPERTIES
  COMPILE_OPTIONS "-fexceptions")
set_source_files_properties(ops/backends/he/matmul_he.cpp PROPERTIES
  COMPILE_OPTIONS "-fexceptions")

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
  ops/backends/ot/triple_ot.cpp
  ops/backends/ot/triple_ot_silent.cpp
  ops/backends/ot/fusion_matmul.cpp
  ops/backends/ot/material_gen.cpp
  ops/backends/ot/gelu_ot.cpp
  ops/backends/ot/softmax_ot.cpp
  ops/backends/ot/layernorm_ot.cpp
  ops/backends/ot/embedding_ot.cpp
  ops/backends/ot/ln_fused_ot.cpp
  ops/backends/fss/relu_fss.cpp
  ops/backends/fss/material_gen.cpp
  ops/backends/gc/relu_gc.cpp
  ops/backends/tee/tee_material.cpp
  ops/backends/gc/material_gen.cpp
  ops/backends/he/matmul_he.cpp
  ops/backends/poly/poly2.cpp
  ops/backends/poly/material_gen.cpp)
target_link_libraries(scl_ops_backends PUBLIC scl_share scl_fss scl_garble scl_he scl_ot scl_runtime scl_registry scl_utils)
target_include_directories(scl_ops_backends PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_ops_backends PUBLIC cxx_std_20)

add_library(scl_ops STATIC
  ops/conv/conv.cpp
  ops/matmul/matmul.cpp
  ops/pool/pool.cpp
  ops/pool/maxpool.cpp
  ops/relu/relu.cpp
  ops/poly/poly.cpp
  ops/transformer/gelu.cpp
  ops/transformer/softmax.cpp
  ops/transformer/layernorm.cpp
  ops/transformer/embedding.cpp
  ops/transformer/ln_fused.cpp
  ops/transformer/attention.cpp)
target_link_libraries(scl_ops PUBLIC scl_ops_backends scl_share scl_runtime scl_registry scl_utils)
target_include_directories(scl_ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_ops PUBLIC cxx_std_20)

# api/：pybind11 Python 绑定（M3-6.4-4，src/api/CMakeLists.txt——option
# SCL_BUILD_PYBIND 默认 ON；pybind11 未找到时 message(STATUS) 跳过）。
add_subdirectory(api)
