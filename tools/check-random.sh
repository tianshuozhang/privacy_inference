#!/usr/bin/env bash
# check-random.sh —— 随机源禁令检查（coding-standard.md §4.3）
#
# 规则：src/crypto、src/share、src/ops 内禁止出现
#   rand( / srand( / random( / std::random_device / mt19937
# GoogleTest 框架文件豁免（其内部实现使用平台随机）。
# 豁免（§4.3 合法源）：getrandom( 系统调用是 prg::seed_from_os 的 OS 熵源
# 入口（唯一合法随机源 sharea::crypto::prg 的种子来源）——负向先行排除。
#
# 用法：tools/check-random.sh [仓库根目录]
# 退出码：0 = 通过；1 = 发现违规；2 = 用法错误
set -euo pipefail

REPO_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# 待检目录（相对 REPO_ROOT）
SCAN_DIRS=(src/crypto src/share src/ops)
# 禁用随机源（ERE 交替；getrandom( 经负向先行豁免——它是 §4.3 合法 OS 熵源）
BAD_PATTERN='(?<!get)rand\(|(?<!get)srand\(|(?<!get)random\(|std::random_device|mt19937'
# 豁免文件名模式（basename 匹配）
EXEMPT_GLOBS=('*gtest*' '*gmock*')

fail_count=0

for dir in "${SCAN_DIRS[@]}"; do
  dir_abs="$REPO_ROOT/$dir"
  [ -d "$dir_abs" ] || continue
  while IFS= read -r -d '' f; do
    base="$(basename "$f")"
    for g in "${EXEMPT_GLOBS[@]}"; do
      # shellcheck disable=SC2254
      case "$base" in
        $g) continue 2 ;;
      esac
    done
    if grep -nEH "$BAD_PATTERN" "$f"; then
      echo "check-random: FAIL: 违规随机源（§4.3）见上方 $f 中的匹配行" >&2
      fail_count=$((fail_count + 1))
    fi
  done < <(find "$dir_abs" -type f \( -name '*.h' -o -name '*.cc' -o -name '*.cpp' \) -print0)
done

if [ "$fail_count" -gt 0 ]; then
  echo "check-random: $fail_count 个文件含违规随机源（唯一合法随机源：sharea::crypto::prg）" >&2
  exit 1
fi

echo "check-random: OK（${SCAN_DIRS[*]} 无违规随机源）"
exit 0
