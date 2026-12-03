#!/usr/bin/env bash
# run-bench-wan.sh —— WAN/netem 塑形基准外层脚本（债务批次 2；
# development-plan.md §4.2 WAN 口径 400Mbps/40ms；benchmarks/SCHEMA.md v1.1
# network 字段 wan-shaped——要求 qdisc 真实生效）。
#
# 流程：探测 sudo/tc/netem → 挂 netem qdisc（lo）→ 跑基准驱动
# （network=wan-shaped）→ 撤销 qdisc（EXIT trap 保证异常退出也撤销）。
#
# 用法（NCS 上）：
#   tools/run-bench-wan.sh <build_dir> <bench_name> [host] [fmt]
#   例：tools/run-bench-wan.sh build-batch2 bench_pika_comparison ncs-aarch64 both
#   --dry-run：不修改系统，输出将执行的 tc 命令序列（sudo 不可用时如实声明，
#   基准不跑——network=wan-shaped 不得在未塑形下产出）。
#
# 可用性探测（如实声明口径）：
#   sudo -n true        —— 免密 sudo 可用性；
#   command -v tc       —— tc 工具存在性；
#   modinfo netem 2>/dev/null 或 tc qdisc add ... netem 试点——netem 内核模块。
# 任一不可用：打印 tc 命令序列（dry-run 等价输出）并退出 0（不是错误——
# 调用方按"未塑形"口径处理，基准驱动如实标 network=lan）。
set -euo pipefail

# ---- 参数 ----
BUILD_DIR="${1:-}"
BENCH="${2:-bench_pika_comparison}"
HOST="${3:-$(hostname 2>/dev/null || echo unknown-host)}"
FMT="${4:-both}"
DRY_RUN=0
for a in "$@"; do
  [ "$a" = "--dry-run" ] && DRY_RUN=1
done

# §4.2 WAN 口径：400Mbps / 40ms 单向时延（loopback 双向各 40ms）。
DEV=lo
NETEM_ARGS="delay 40ms rate 400mbit"

echo "[run-bench-wan] build_dir=$BUILD_DIR bench=$BENCH host=$HOST fmt=$FMT dry_run=$DRY_RUN"

# ---- 可用性探测 ----
SUDO_OK=0
TC_OK=0
NETEM_OK=0

if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
  SUDO_OK=1
  echo "[run-bench-wan] sudo: available (passwordless)"
else
  echo "[run-bench-wan] sudo: NOT available (no passwordless sudo)"
fi

if command -v tc >/dev/null 2>&1; then
  TC_OK=1
  echo "[run-bench-wan] tc: available ($(command -v tc))"
else
  echo "[run-bench-wan] tc: NOT available"
fi

if [ "$TC_OK" = 1 ]; then
  # netem 内核模块探测：modinfo 读模块元数据（root 不需要）；模块内建
  # （无 .ko）时 modinfo 失败但 sch_netem 仍在内核——补模块文件查找兜底。
  if modinfo sch_netem >/dev/null 2>&1 || \
     ls "/usr/lib/modules/$(uname -r)/kernel/net/sched/"sch_netem.ko* >/dev/null 2>&1; then
    NETEM_OK=1
    echo "[run-bench-wan] netem: supported by kernel (sch_netem module present)"
  else
    echo "[run-bench-wan] netem: NOT found (no sch_netem module)"
  fi
fi

# ---- 不可用：dry-run 输出（如实声明，不产 wan-shaped 数据）----
if [ "$DRY_RUN" = 1 ] || [ "$SUDO_OK" = 0 ] || [ "$TC_OK" = 0 ] || [ "$NETEM_OK" = 0 ]; then
  echo "[run-bench-wan] DRY-RUN（netem 塑形不可用或显式 --dry-run）——"
  echo "  将执行的 tc 命令序列（手动以 root 执行后跑 network=wan-shaped）："
  echo "    sudo tc qdisc add dev $DEV root netem $NETEM_ARGS"
  echo "    <run> $BUILD_DIR/$BENCH $HOST $FMT wan-shaped"
  echo "    sudo tc qdisc del dev $DEV root"
  echo "[run-bench-wan] 未塑形下不跑 wan-shaped 基准（SCHEMA.md v1.1 §4-5："
  echo "  wan-shaped 要求 qdisc 真实生效；netem 不可用时如实标 lan）"
  exit 0
fi

# ---- 塑形跑（qdisc 挂接 → 基准 → 撤销；EXIT trap 兜底撤销）----
QDISC_ACTIVE=0
cleanup() {
  if [ "$QDISC_ACTIVE" = 1 ]; then
    echo "[run-bench-wan] cleanup: tc qdisc del dev $DEV root"
    sudo tc qdisc del dev "$DEV" root 2>/dev/null || true
    QDISC_ACTIVE=0
  fi
}
trap cleanup EXIT INT TERM

echo "[run-bench-wan] applying: tc qdisc add dev $DEV root netem $NETEM_ARGS"
sudo tc qdisc add dev "$DEV" root netem $NETEM_ARGS
QDISC_ACTIVE=1

# 挂接确认（驱动启动时也查——双保险）。
if tc qdisc show dev "$DEV" 2>/dev/null | grep -q netem; then
  echo "[run-bench-wan] netem qdisc confirmed on $DEV"
else
  echo "[run-bench-wan] ERROR: netem qdisc not confirmed — aborting (no data)" >&2
  exit 1
fi

if [ -z "$BUILD_DIR" ] || [ ! -x "$BUILD_DIR/$BENCH" ]; then
  echo "[run-bench-wan] ERROR: bench binary not found: $BUILD_DIR/$BENCH" >&2
  exit 1
fi

echo "[run-bench-wan] running: $BUILD_DIR/$BENCH $HOST $FMT wan-shaped"
"$BUILD_DIR/$BENCH" "$HOST" "$FMT" "wan-shaped"
STATUS=$?

# qdisc 撤销（cleanup trap 也会跑——幂等）。
cleanup
trap - EXIT INT TERM

exit $STATUS
