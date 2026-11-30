# RunCheckScript.cmake —— 以可移植方式执行 tools/check-*.sh 的 CMake 脚本包装。
#
# 为什么经由本文件：ctest COMMAND 直接调 .sh 在跨平台上不可移植；
# 统一为 bash <script> <repo_root>（POSIX 目标 NCS 与开发者本机 Git Bash 一致）。
#
# 参数（add_test 传 -D 变量，避免 cmake -P 位置参数解析歧义）：
#   CHECK_SCRIPT —— tools/ 下脚本文件名
#   REPO_ROOT   —— 仓库根绝对路径
find_program(BASH_EXECUTABLE NAMES bash REQUIRED)

set(cmd "${BASH_EXECUTABLE}" "${REPO_ROOT}/tools/${CHECK_SCRIPT}" "${REPO_ROOT}")
execute_process(
  COMMAND ${cmd}
  WORKING_DIRECTORY "${REPO_ROOT}"
  RESULT_VARIABLE rc)

if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${CHECK_SCRIPT} failed with exit code ${rc}")
endif()
