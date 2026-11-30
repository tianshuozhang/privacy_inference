# tests/ 构建（development-plan.md §5.4/§8、coding-standard.md §8）
#
# M1-6.1-1：最小闭环——仅 smoke test（简单 assert main，输出 PASS），
# GoogleTest 在 6.1-3 前不引入（避免第三方依赖阻塞最小闭环；分层后续接入：
# sim/ 协议仿真、ct/ ct-grind、pbt/ 属性测试、net/ 真实网络）。

add_executable(smoke_test smoke_test.cc)
target_link_libraries(smoke_test PRIVATE scl_utils)
target_compile_features(smoke_test PRIVATE cxx_std_20)

add_test(NAME smoke_test COMMAND smoke_test)

# registry：注册/查询/冲突/list_backends/MaterialTypeId/Shape/MaterialHandle
# move 零化语义/IMaterialSource 接口（M1-6.1-2）
add_executable(registry_test registry_test.cc)
target_link_libraries(registry_test PRIVATE scl_registry)
target_compile_features(registry_test PRIVATE cxx_std_20)

add_test(NAME registry_test COMMAND registry_test)

# prg：NIST KAT（FIPS-197 C.1 + SP 800-38A F.5.1）、重放/续流/异种子、
# derive_child 隔离、NEON vs ref 对拍（aarch64）、SecureBuffer 擦除（M1-6.1-3）
add_executable(prg_test prg_test.cc)
target_link_libraries(prg_test PRIVATE scl_prg)
target_compile_features(prg_test PRIVATE cxx_std_20)

add_test(NAME prg_test COMMAND prg_test)

# runtime：SimChannel 双向收发+字节计数（PBT 属性）、MaterialPool put/acquire/
# 短缺/shape 匹配、LocalMaterialSource+generator 注册、线程池 par_for 并行
# 正确性+worker Prg 流不重叠、make_party 组装（M1-6.1-4）
add_executable(runtime_test runtime_test.cc)
target_link_libraries(runtime_test PRIVATE scl_runtime)
target_compile_features(runtime_test PRIVATE cxx_std_20)

add_test(NAME runtime_test COMMAND runtime_test)
