#!/usr/bin/env bash
# check-threads.sh —— 线程池纪律检查（coding-standard.md §6.1）
#
# 规则：src/crypto、src/ops 内禁止
#   std::thread / std::async / std::jthread
# 线程只能经 runtime/ 提供的唯一线程池（make_party 的 threads 参数）；
# 并行 for 用 runtime::par_for 封装。
#
# 用法：tools/check-threads.sh [仓库根目录]
# 退出码：0 = 通过；1 = 发现违规；2 = 用法错误
set -euo pipefail

REPO_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

SCAN_DIRS=(src/crypto src/ops)
BAD_PATTERN='std::thread|std::jthread|std::async'

fail_count=0

for dir in "${SCAN_DIRS[@]}"; do
  dir_abs="$REPO_ROOT/$dir"
  [ -d "$dir_abs" ] || continue
  while IFS= read -r -d '' f; do
    if grep -nEH "$BAD_PATTERN" "$f"; then
      echo "check-threads: FAIL: 自建线程（§6.1）见上方 $f 中的匹配行；线程统一由 runtime/ 线程池提供，并行 for 用 runtime::par_for" >&2
      fail_count=$((fail_count + 1))
    fi
  done < <(find "$dir_abs" -type f \( -name '*.h' -o -name '*.cc' -o -name '*.cpp' \) -print0)
done

if [ "$fail_count" -gt 0 ]; then
  echo "check-threads: $fail_count 个文件含违规线程创建" >&2
  exit 1
fi

echo "check-threads: OK（${SCAN_DIRS[*]} 无违规线程创建）"
exit 0
