# tests/ 构建（development-plan.md §5.4/§8、coding-standard.md §8）
#
# M1-6.1-1：最小闭环——仅 smoke test（简单 assert main，输出 PASS），
# GoogleTest 在 6.1-3 前不引入（避免第三方依赖阻塞最小闭环；分层后续接入：
# sim/ 协议仿真、ct/ ct-grind、pbt/ 属性测试、net/ 真实网络）。

add_executable(smoke_test smoke_test.cc)
target_link_libraries(smoke_test PRIVATE scl_utils)
target_compile_features(smoke_test PRIVATE cxx_std_20)

add_test(NAME smoke_test COMMAND smoke_test)
