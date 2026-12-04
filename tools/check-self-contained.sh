#!/usr/bin/env bash
# check-self-contained.sh —— 公开头自包含检查（A 档批 1 任务 3）
#
# 规则（coding-standard §2.2 / include 自包含）：src/ 全部公开头（.h）
# 必须自包含——单独 include 任一头文件的空 TU 必须*独立编译通过*
# （不依赖包含顺序、不依赖 TU 中先出现的符号）。不自包含 = 真缺陷
# （调用方 include 该头时因缺失传递依赖而编译失败，或更隐蔽地依赖
# 别的头偶然先引入的符号）。
#
# 实现口径：
#   - 每个 src/**/*.h 生成一个临时空 TU：`#include "<相对路径>"`
#   - c++ -std=c++20 -fsyntax-only -I src 编译；失败头列出（补 include 修复）
#   - **编译器可用性**：需要 c++/g++/clang++ 任一；找不到 = 退出 2（脚本
#     环境错误而非检查失败——CI/开发者本机无编译器时不误报）
#   - **豁免模式**（与既有 check-*.sh 同结构——如 check-deps.sh 的 legacy/
#     tools/ 豁免）：
#     1. SEAL 传递依赖头：src/crypto/he/he_bfv.h 与 src/ops/backends/he/
#        matmul_he.h —— 两者 include <seal/seal.h>（直接或经 he_bfv.h 传递；
#        第三方 SEAL，仅 NCS 构建树可见，coding-standard §3 SEAL 例外注）；
#        检查环境无 SEAL 头时豁免（豁免计数如实打印，不是静默跳过；NCS
#        完整构建树内由 he_test/构建系统实际覆盖编译）
#     2. 平台专用头（aes_neon_impl.h/aes_avx2_impl.h）**不豁免**：
#        aes_neon_impl.h 自身无平台门控（.cpp 侧门控），任何环境都
#        应能 syntax-only 编译；aes_avx2_impl.h 有 __x86_64__ && __AES__
#        门控（无 AES-NI 的编译命令下编译为空——也通过）
#
# 用法：tools/check-self-contained.sh [仓库根目录]
# 退出码：0 = 通过；1 = 发现不自包含头；2 = 用法/环境错误
set -euo pipefail

REPO_ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# ---- 编译器探测（c++ > g++ > clang++）----
CXX_BIN=""
for cand in c++ g++ clang++; do
  if command -v "$cand" > /dev/null 2>&1; then
    CXX_BIN="$cand"
    break
  fi
done
if [ -z "$CXX_BIN" ]; then
  echo "check-self-contained: ERROR: 未找到 c++/g++/clang++（本脚本需要编译器做 -fsyntax-only 检查）" >&2
  exit 2
fi

# ---- SEAL 可用性探测（豁免决策依据）----
SEAL_AVAILABLE=0
if printf '#include <seal/seal.h>\nint main(){return 0;}\n' | \
   "$CXX_BIN" -std=c++20 -fsyntax-only -x c++ - > /dev/null 2>&1; then
  SEAL_AVAILABLE=1
fi

TMPDIR_TU="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_TU"' EXIT

fail_count=0
check_count=0
exempt_count=0

# 遍历 src/ 全部头（相对 src/ 的路径即 include 名——M1-6.1-2 定稿）。
while IFS= read -r -d '' header; do
  rel="${header#"$REPO_ROOT/src/"}"
  check_count=$((check_count + 1))

  # 豁免：SEAL 传递依赖头（直接 include he_bfv.h 或被其包含）且检查环境无 SEAL。
  case "$rel" in
    crypto/he/he_bfv.h|ops/backends/he/matmul_he.h)
      if [ "$SEAL_AVAILABLE" -eq 0 ]; then
        echo "check-self-contained: EXEMPT: $rel（<seal/seal.h> 在本环境不可得——NCS 完整构建树内由 he_test/构建系统实际覆盖）"
        exempt_count=$((exempt_count + 1))
        continue
      fi
      ;;
  esac

  tu="$TMPDIR_TU/tu.cc"
  printf '#include "%s"\nint main() { return 0; }\n' "$rel" > "$tu"
  if ! "$CXX_BIN" -std=c++20 -fsyntax-only -I "$REPO_ROOT/src" "$tu" \
       > "$TMPDIR_TU/err.txt" 2>&1; then
    echo "check-self-contained: FAIL: $rel 不自包含（空 TU 编译失败——缺传递 include）" >&2
    sed 's/^/    /' "$TMPDIR_TU/err.txt" | head -8 >&2
    fail_count=$((fail_count + 1))
  fi
done < <(find "$REPO_ROOT/src" -type f -name '*.h' -print0 | sort -z)

if [ "$fail_count" -gt 0 ]; then
  echo "check-self-contained: $fail_count 个头不自包含（共检查 $check_count，豁免 $exempt_count）" >&2
  exit 1
fi

echo "check-self-contained: OK（src/ $check_count 个头全部自包含；SEAL 豁免 $exempt_count $([ "$SEAL_AVAILABLE" -eq 0 ] && echo '（无 SEAL 环境）' || echo '（未触发——环境有 SEAL）')）"
exit 0
