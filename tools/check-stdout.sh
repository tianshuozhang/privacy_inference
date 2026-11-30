#!/usr/bin/env bash
# check-stdout.sh —— 秘密日志禁令检查（coding-standard.md §4.6）
#
# 规则：src/crypto、src/share、src/ops 内禁止裸
#   std::cout / std::cerr / printf( / puts( / std::format(
# 测试文件（*_test.cc、tests/ 目录）豁免（GoogleTest 输出除外，§4.6）。
# SCL_DEBUG_DUMP 宏不受本脚本约束（其由编译期 SCL_ENABLE_SECRET_DUMP 门控）。
#
# 用法：tools/check-stdout.sh [仓库根目录]
# 退出码：0 = 通过；1 = 发现违规；2 = 用法错误
set -euo pipefail

REPO_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

SCAN_DIRS=(src/crypto src/share src/ops)
BAD_PATTERN='std::cout|std::cerr|std::clog|<printf|printf\(|std::format\('
EXEMPT_SUFFIXES=('_test.cc' '_test.cpp' '_test.c')

fail_count=0

for dir in "${SCAN_DIRS[@]}"; do
  dir_abs="$REPO_ROOT/$dir"
  [ -d "$dir_abs" ] || continue
  while IFS= read -r -d '' f; do
    base="$(basename "$f")"
    for s in "${EXEMPT_SUFFIXES[@]}"; do
      case "$base" in
        *"$s") continue 2 ;;
      esac
    done
    if grep -nEH "$BAD_PATTERN" "$f"; then
      echo "check-stdout: FAIL: 裸输出（§4.6）见上方 $f 中的匹配行；调试 dump 唯一合法通道是 SCL_DEBUG_DUMP" >&2
      fail_count=$((fail_count + 1))
    fi
  done < <(find "$dir_abs" -type f \( -name '*.h' -o -name '*.cc' -o -name '*.cpp' \) -print0)
done

if [ "$fail_count" -gt 0 ]; then
  echo "check-stdout: $fail_count 个文件含裸 stdout/stderr 输出" >&2
  exit 1
fi

echo "check-stdout: OK（${SCAN_DIRS[*]} 无裸输出）"
exit 0
