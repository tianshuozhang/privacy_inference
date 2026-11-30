# src/ 构建占位（development-plan.md §5.4）
#
# M1-6.1-1 只落 utils（result/secure_wipe）；registry/crypto/share/ops/runtime/api
# 由后续任务（§6.1-2..7）逐个接入。
#
# crypto/ 接入时（§6.1-3 起）追加：
#   target_compile_options(scl_crypto PUBLIC -fno-exceptions)
#   （coding-standard §3：crypto/ 目录额外 -fno-exceptions）

# 库级 include 路径：src/ 为根，库内 include 统一 "scl/..." 前缀——
# 依赖方向检查脚本（tools/check-deps.sh）按此前缀识别。
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# utils：安全擦除实现（header-only 部分：result.h；secure_wipe 需要 .cpp）
add_library(scl_utils STATIC
  utils/secure_wipe.cpp)
target_include_directories(scl_utils PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(scl_utils PUBLIC cxx_std_20)
