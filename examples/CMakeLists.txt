# examples/ 构建（development-plan.md §6.1-8、§5.4）
#
# examples 不进 ctest（独立可执行示例——验证/演示用途；其核心逻辑的测试化
# 副本进 tests/sim_test.cc）。
# 依赖 tests/sim/sim.h（仿真器基础设施）：include 路径加 tests/。

add_executable(mnist_lenet mnist_lenet/mnist_lenet.cc)
target_link_libraries(mnist_lenet PRIVATE scl_ops scl_share scl_prg)
target_include_directories(mnist_lenet PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(mnist_lenet PRIVATE cxx_std_20)
