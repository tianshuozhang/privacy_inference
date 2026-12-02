#!/usr/bin/env bash
# migrate-namespace-scl-to-sharea.sh —— 全库 namespace 迁移 scl→sharea
# （用户决策：库名 libsharea；执行前必须与并行 agent 协调冲突窗口）
#
# 迁移内容（sed 全库 src/ tests/ benchmarks/ examples/）：
#   1. namespace scl {  → namespace sharea {
#   2. namespace scl::  → namespace sharea::
#   3. scl::            → sharea::
#   4. 头守卫 SCL_      → SHAREA_（SCL_CRYPTO_... → SHAREA_CRYPTO_... 等）
#   5. 宏前缀决策：SCL_TRY/SCL_UNWRAP/SCL_REGISTER_BACKEND/SCL_CT* 保持 SCL_ 不变
#      （SCL = SecureComputeLib 缩写已是 API 稳定面——README 已声明；
#       若需彻底统一另走 §0 流程）
#   6. using namespace scl → using namespace sharea
#   7. check-deps.sh / CMake（scl_ 目标名 scl_utils 等）保持不动——
#      CMake 目标名 scl_* 是构建系统内部名，不是用户 API（README 架构
#      图不展示目标名）
#
# 执行后必须：NCS 全量重建 + ctest 21/21 + check-*.sh 全过。
set -euo pipefail
cd "$(dirname "$0")/.."
FILES=$(git ls-files 'src/**' 'tests/**' 'benchmarks/**' 'examples/**' '*.h' '*.cpp' '*.cc' 2>/dev/null | grep -E '\.(h|cpp|cc)$' | grep -v legacy/)
echo "migrating ${#FILES[@]} files: scl → sharea ..."
for f in $FILES; do
  sed -i \
    -e 's/namespace scl {/namespace sharea {/g' \
    -e 's/namespace scl::/namespace sharea::/g' \
    -e 's/\bscl::/sharea::/g' \
    -e 's/using namespace scl;/using namespace sharea;/g' \
    -e 's/using namespace scl::/using namespace sharea::/g' \
    -e 's/#ifndef SCL_/#ifndef SHAREA_/g' \
    -e 's/#define SCL_/#define SHAREA_/g' \
    -e 's/#endif  \/\/ SCL_/#endif  \/\/ SHAREA_/g' \
    -e 's/#endif \/\/ SCL_/#endif \/\/ SHAREA_/g' \
    "$f"
done
echo "done. now rebuild on NCS and run full ctest."
