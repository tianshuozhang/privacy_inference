#!/usr/bin/env bash
# check-ct-tags.sh —— 常量时间标注配对检查（coding-standard.md §4.1）
#
# 规则：常量时间函数的标注必须成对出现：
#   - 文档注释标签  SCL_CT:
#   - 属性标注     [[clang::annotate("scl-constant-time")]]
# 只出现其一视为标注不完整（ct-grind/dudect 按二者定位函数，缺一不可）。
#
# 检查粒度：单文件内两种标签出现次数是否一致（行级配对无法可靠 grep——
# 注释与属性可能分行；文件级配对是可执行的下界检查，精确配对由 review 承担）。
#
# 用法：tools/check-ct-tags.sh [仓库根目录]
# 退出码：0 = 通过；1 = 发现违规；2 = 用法错误
set -euo pipefail

REPO_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

SCAN_DIRS=(src)
fail_count=0

for dir in "${SCAN_DIRS[@]}"; do
  dir_abs="$REPO_ROOT/$dir"
  [ -d "$dir_abs" ] || continue
  while IFS= read -r -d '' f; do
    ct_doc=$(grep -cE 'SCL_CT:' "$f" || true)
    ct_attr=$(grep -cF '[[clang::annotate("scl-constant-time")]]' "$f" || true)
    if [ "$ct_doc" -ne "$ct_attr" ]; then
      echo "check-ct-tags: FAIL: $f：SCL_CT: 注释 $ct_doc 处 vs annotate 属性 $ct_attr 处（§4.1 要求成对出现）" >&2
      fail_count=$((fail_count + 1))
    fi
  done < <(find "$dir_abs" -type f \( -name '*.h' -o -name '*.cc' -o -name '*.cpp' \) -print0)
done

if [ "$fail_count" -gt 0 ]; then
  echo "check-ct-tags: $fail_count 个文件 CT 标注不成对" >&2
  exit 1
fi

echo "check-ct-tags: OK（CT 标注成对）"
exit 0
