# benchmarks/ 构建（development-plan.md §6.1-8、§4.3 kernel 级微基准）
#
# 微基准不进 ctest（性能测试单独跑——coding-standard §8 测试三层不含性能；
# 性能回归门 M5 CI 接入）。
# 驱动依赖 tests/sim/sim.h（仿真器基础设施——微基准跑 SimChannel 本地模式，
# loopback LAN 语义，§4.2）：include 路径加 tests/。
# 结果输出到 benchmarks/results/（驱动 stdout 输出，调用方重定向；
# .gitignore 全部结果文件，样例 JSON 入库）。

# bench_matmul：M2-6.3-3 起 he 后端接入（链接 scl_he——SEAL 依赖传导；
# 后端遍历经注册表 list_backends，驱动无需逐后端分支——适配在驱动内
# per-backend 数据形态分支（ot 份额 W / he LocalPlain W））。
# -fexceptions：SEAL 头例外（src/CMakeLists.txt he_bfv.h 注——include
# matmul_he.h -> he_bfv.h -> seal.h 链）。
set_source_files_properties(bench_matmul.cpp PROPERTIES COMPILE_OPTIONS "-fexceptions")
add_executable(bench_matmul
  bench_matmul.cpp
  bench_framework.cpp)
target_link_libraries(bench_matmul PRIVATE scl_ops scl_share scl_prg scl_he)
target_include_directories(bench_matmul PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/benchmarks
  ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(bench_matmul PRIVATE cxx_std_20)

add_executable(bench_relu
  bench_relu.cpp
  bench_framework.cpp)
target_link_libraries(bench_relu PRIVATE scl_ops scl_share scl_prg)
target_include_directories(bench_relu PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/benchmarks
  ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(bench_relu PRIVATE cxx_std_20)
