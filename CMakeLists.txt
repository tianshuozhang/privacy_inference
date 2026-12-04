# SecureComputeLib 顶层构建（development-plan.md §2.4/§5.4、coding-standard.md §3）
#
# 工程约束：
# - CMake >= 3.16（主文档 §2.4；NCS 实测 3.22）；
# - C++20，无 RTTI（-fno-rtti），异常仅 api 边界（crypto/ 额外 -fno-exceptions）；
# - 告警基线（coding-standard §3）：-Wall -Wextra -Wconversion -Wsign-conversion
#   -Wshadow -Wcast-align -Wpedantic，-Werror 全开；
# - legacy/ 不参与构建（只读存档）。
cmake_minimum_required(VERSION 3.16)

project(secure_compute_lib
  VERSION 0.1.0
  DESCRIPTION "SecureComputeLib: kernel-level pluggable secure inference library"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- 告警基线（coding-standard §3，-Werror 全开）----
add_compile_options(
  -Wall
  -Wextra
  -Wconversion
  -Wsign-conversion
  -Wshadow
  -Wcast-align
  -Wpedantic
  -Werror)

# RTTI 全禁（coding-standard §3：类型擦除 Share 是官方唯一逃生舱）
add_compile_options(-fno-rtti)

# ---- 子目录 ----
add_subdirectory(src)
enable_testing()
add_subdirectory(tests)

# benchmarks/ 与 examples/（M1-6.1-8）：微基准与示例可执行——不进 ctest
# （性能测试单独跑；examples 为独立演示——核心逻辑测试化副本在 tests/sim_test.cc）。
add_subdirectory(benchmarks)
add_subdirectory(examples)

# ---- tools/check-*.sh 注册为 ctest 自定义测试 ----
# 经 cmake -P 包装执行（跨平台找 bash；NCS 原生、Windows Git Bash 均可）。
# 测试名与脚本名映射：check_random -> check-random.sh 等（下划线转连字符）。
foreach(test_name IN ITEMS check_random check_stdout check_threads check_deps check_ct_tags check_self_contained)
  string(REPLACE "_" "-" script_name "${test_name}")
  add_test(
    NAME ${test_name}
    COMMAND ${CMAKE_COMMAND}
            -DCHECK_SCRIPT=${script_name}.sh
            -DREPO_ROOT=${CMAKE_SOURCE_DIR}
            -P ${CMAKE_SOURCE_DIR}/cmake/RunCheckScript.cmake)
endforeach()
