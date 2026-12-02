# examples/ 构建（development-plan.md §6.1-8、§5.4、§6.3-7 CIFAR ResNet-18）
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

# cifar_resnet：M2-6.3-7 CIFAR ResNet-18 端到端示例（conv→relu→pool→fc 全链
# 两方仿真 vs 明文对拍；AvgPool 替代 MaxPool，合成权重——简化声明见 .cc 头注）。
add_executable(cifar_resnet cifar_resnet/cifar_resnet.cc)
target_link_libraries(cifar_resnet PRIVATE scl_ops scl_share scl_prg)
target_include_directories(cifar_resnet PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(cifar_resnet PRIVATE cxx_std_20)

# bert_base：M3-6.4-5 BERT 端到端示例（embedding → [ln_fused → gelu(→截6位)
# → ln_fused] ×2 → 输出投影全链两方仿真 vs 明文 oracle 对拍；合成权重
# BERT-mini——降级/容差预算声明见 .cc 头注）。
add_executable(bert_base bert_base/bert_base.cc)
target_link_libraries(bert_base PRIVATE scl_ops scl_share scl_prg)
target_include_directories(bert_base PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(bert_base PRIVATE cxx_std_20)
