# src/api/ 构建（development-plan.md §6.4-4）
#
# pybind11 绑定模块 sharea.<ABI-tag>.so：option SCL_BUILD_PYBIND 默认 ON；
# find_package(pybind11 CONFIG) 失败 message(STATUS) + 跳过（不破坏既有
# 构建/ctest——pybind11 不存在时整个子目录静默让空）。
#
# 链接面：scl_ops scl_share scl_prg（不链 scl_he——避免 SEAL 依赖；
# scl_ops PUBLIC 传递 scl_ops_backends/scl_share/scl_runtime/...）。
# 编译标志坑（NCS 实测，如实记录）：
# 1. scl_prg PUBLIC -fno-exceptions 经链接传播 + pybind11::lto INTERFACE 拼在
#    target_compile_options 之后——PRIVATE -fexceptions 会被末位 -fno-exceptions
#    压制。用 set_source_files_properties 源属性（与 src/CMakeLists.txt 的
#    he_bfv.cpp / tests/CMakeLists.txt 的 he_test.cc 同模式——源属性追加在
#    全部标志之后，最终生效）。
# 2. 顶层 add_compile_options(-fno-rtti) 传播进绑定 TU——本 venv 的 pybind11
#    3.1.0 头在 smart_holder 路径硬用 typeid/std::function::target（无
#    PYBIND11_NO_RTTI 逃生舱），必须源级 -frtti 覆盖（pybind 官方"支持
#    -fno-rtti"的口径对 3.1.0 smart_holder 不成立——NCS 实测 120 errors）。
#    RTTI 代码生成仅限本绑定 TU，库内热路径零 RTTI 保持不变。
# TU 拉入锚（注册表）在 pybind.cpp（tests/ops_test.cc 61-70 模式）。

option(SCL_BUILD_PYBIND "Build pybind11 Python bindings" ON)

if(SCL_BUILD_PYBIND)
  find_package(pybind11 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    message(STATUS "scl_pybind: pybind11 not found -- skipping Python bindings")
    return()
  endif()

  pybind11_add_module(sharea pybind/pybind.cpp)
  target_link_libraries(sharea PRIVATE scl_ops scl_share scl_prg)
  # tests/ include：sim/sim.h（便捷双方 API 用 SimPair）。
  target_include_directories(sharea PRIVATE ${CMAKE_SOURCE_DIR}/tests)
  # -lstdc++ 前置（链接坑 3，NCS 实测）：绑定 TU -frtti 后引用
  # typeinfo(std::logic_error)（弱符号）——若 libstdc++ 排在静态档之后，
  # ld 会为该弱定义从 libscl_he.a 抽出 he_bfv.cpp.o（连带非 PIC 的
  # libseal.a 引用 + R_AARCH64_ADR_PREL_PG_HI21 报错）。link_options 位
  # 置在全部静态档之前，先解析后不复抽。
  target_link_options(sharea PRIVATE "LINKER:-lstdc++")
  # api 边界异常 + RTTI：源属性（追加在 flags.make 尾部，压制传播链；
  # 见文件头"编译标志坑"注）。
  set_source_files_properties(pybind/pybind.cpp PROPERTIES
    COMPILE_OPTIONS "-fexceptions;-frtti")

  # 模块输出进 build 目录（Python 测试 PYTHONPATH 指向 ${CMAKE_BINARY_DIR}）。
  set_target_properties(sharea PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
