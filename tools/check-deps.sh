#!/usr/bin/env bash
# check-deps.sh —— include 依赖方向检查（development-plan.md §5.1-6，可执行 grep 版）
#
# 规则（主文档 §5.1 依赖规则）：
#   1. crypto/ 不得 include share/ops/runtime/api 的头（零上层依赖；
#      仅可用 registry 纯数据类型与同层 crypto 头）；
#   2. share/ 不得 include crypto/ot|fss|he|garble 的协议头
#      （随机性只经 IMaterialSource 类型擦除获得；share 内部依赖允许）；
#   3. ops/ 横向禁依赖：ops/matmul 不得 include ops/relu|conv|pool|transformer，
#      反之亦同（算子组合只发生在 api/ 层或用户代码）；
#   4. runtime/ 不得 include share/ops/api 的头；
#   5. registry/ 零上层依赖：只允许标准库与 utils 头（utils 与 registry 同为
#      中性基础层，M1-6.1-2 依赖决策）；禁 include crypto/share/ops/runtime/api。
#   6. utils/ 同为中性基础层：禁 include crypto/share/ops/runtime/api/registry
#      之外任何模块头（当前 utils 零库内依赖，出现任何 src 层头即违规）。
#
# include 识别：#include "..." 形式的库内相对 include（include 根 = src/，
# M1-6.1-2 定稿：include 路径与 src/ 目录结构一致，"utils/result.h" 等；
# coding-standard §2.2 的 scl/ 前缀为未来 install 前缀，安装时映射——
# 本脚本按首段路径识别层级归属）。标准库/第三方 <...> 不检查。
# legacy/ 与 tools/ 不在检查范围。
#
# 用法：tools/check-deps.sh [仓库根目录]
# 退出码：0 = 通过；1 = 发现违规；2 = 用法错误
set -euo pipefail

REPO_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

fail_count=0

# 辅助：列出 dir 下所有源文件 include 的库内 "..." 头（相对 src/ 根）
includes_in() {
  local dir_abs="$1"
  [ -d "$dir_abs" ] || return 0
  find "$dir_abs" -type f \( -name '*.h' -o -name '*.cc' -o -name '*.cpp' \) -print0 |
    xargs -0 -r grep -hE '^\s*#\s*include\s+"' 2>/dev/null |
    sed -E 's/.*#include\s+"([^"]+)".*/\1/' | sort -u
}

# 规则 1：crypto/ 禁上层头（share/ops/runtime/api）
while IFS= read -r inc; do
  case "$inc" in
    share/*|ops/*|runtime/*|api/*)
      echo "check-deps: FAIL: crypto -> $inc（§5.1-3：crypto 零上层依赖，仅 registry/utils 与同层 crypto 头）" >&2
      fail_count=$((fail_count + 1))
      ;;
  esac
done < <(includes_in "$REPO_ROOT/src/crypto")

# 规则 2：share/ 禁 crypto 协议头（prg 基础件也不直接 include——随机性经 IMaterialSource）
while IFS= read -r inc; do
  case "$inc" in
    crypto/*)
      echo "check-deps: FAIL: share -> $inc（§5.1-4：协议随机性只经 IMaterialSource/MaterialPool 类型擦除获得）" >&2
      fail_count=$((fail_count + 1))
      ;;
  esac
done < <(includes_in "$REPO_ROOT/src/share")

# 规则 3：ops 横向禁依赖（matmul vs relu/conv/pool/transformer 等）
for op in matmul conv relu pool transformer; do
  while IFS= read -r inc; do
    case "$inc" in
      ops/*)
        other="${inc#ops/}"
        other="${other%%/*}"
        if [ "$other" != "$op" ] && [ "$other" != "backends" ]; then
          echo "check-deps: FAIL: ops/$op -> $inc（§5.1-5：禁止横向依赖，算子组合只在 api/ 层）" >&2
          fail_count=$((fail_count + 1))
        fi
        ;;
    esac
  done < <(includes_in "$REPO_ROOT/src/ops/$op")
done

# 规则 4：runtime/ 禁上层头（share/ops/api）
while IFS= read -r inc; do
  case "$inc" in
    share/*|ops/*|api/*)
      echo "check-deps: FAIL: runtime -> $inc（§5.1-1：只允许向下依赖）" >&2
      fail_count=$((fail_count + 1))
      ;;
  esac
done < <(includes_in "$REPO_ROOT/src/runtime")

# 规则 5：registry/ 零上层依赖（只许标准库与 utils 头；utils 为中性基础层；
# registry/* 同目录头合法——registry 内部实现文件）
while IFS= read -r inc; do
  case "$inc" in
    utils/*|registry/*)
      ;;
    *)
      echo "check-deps: FAIL: registry -> $inc（registry 零上层依赖，M1-6.1-2：只允许标准库与 utils 头）" >&2
      fail_count=$((fail_count + 1))
      ;;
  esac
done < <(includes_in "$REPO_ROOT/src/registry")

# 规则 6：utils/ 中性基础层（零库内依赖；utils/* 同目录头 = 自身实现头，
# 合法——其余任何 src 层头违规）
while IFS= read -r inc; do
  case "$inc" in
    utils/*)
      ;;
    *)
      echo "check-deps: FAIL: utils -> $inc（utils 为中性基础层，零库内依赖）" >&2
      fail_count=$((fail_count + 1))
      ;;
  esac
done < <(includes_in "$REPO_ROOT/src/utils")

if [ "$fail_count" -gt 0 ]; then
  echo "check-deps: $fail_count 处依赖方向违规" >&2
  exit 1
fi

echo "check-deps: OK（依赖方向合规）"
exit 0
