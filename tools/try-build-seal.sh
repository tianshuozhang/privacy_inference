#!/usr/bin/env bash
# try-build-seal.sh —— SEAL aarch64 试编译（development-plan.md §6.1-9/§8）
#
# 已验证通过的完整流程见 docs/seal-trybuild-m1.md（2026-12-01 NCS 实测：
# SEAL v4.7.3 编译成功 + BFV 冒烟 OK）。本脚本固化该流程。
#
# 前置（NCS 网络封锁，全部源码需本地中转）：
#   NCS: ~/seal-src   SEAL v4.7.3 源码（本地 git clone --depth 1 --branch v4.7.3
#                      https://github.com/microsoft/SEAL.git -> tar -> scp）
#   NCS: ~/zlib-dl    zlib 源码（github.com/madler/zlib）
#   NCS: ~/zstd-dl    zstd 源码（github.com/facebook/zstd）
# 用法：tools/try-build-seal.sh [seal源码目录]   # 默认 ~/seal-src
# 退出码：0=通过；1=构建失败；2=源码缺失
set -euo pipefail

SEAL_SRC="${1:-${SEAL_SRC:-$HOME/seal-src}}"
OUT="$HOME/seal-build-m1"
ZLIB_DIR="${ZLIB_DIR:-$HOME/zlib-dl}"
ZSTD_DIR="${ZSTD_DIR:-$HOME/zstd-dl}"

if [ ! -f "$SEAL_SRC/CMakeLists.txt" ]; then
  echo "ERROR: $SEAL_SRC 不是 SEAL 源码目录（无 CMakeLists.txt）"
  echo "  中转流程见 docs/seal-trybuild-m1.md"
  exit 2
fi

echo "== SEAL aarch64 试编译（M1-6.1-9）=="
echo "src: $SEAL_SRC  zlib: $ZLIB_DIR  zstd: $ZSTD_DIR"
cmake -S "$SEAL_SRC" -B "$OUT" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSEAL_BUILD_DEPS=ON \
  -DSEAL_USE_MSGSL=OFF \
  -DSEAL_BUILD_BENCH=OFF \
  -DSEAL_BUILD_TESTS=OFF \
  -DSEAL_BUILD_EXAMPLES=OFF \
  -DFETCHCONTENT_SOURCE_DIR_ZLIB="$ZLIB_DIR" \
  -DFETCHCONTENT_SOURCE_DIR_ZSTD="$ZSTD_DIR"
cmake --build "$OUT" -j "$(nproc)"

echo "== 链接冒烟（含真实 BFV 上下文）=="
cat > /tmp/seal_smoke.cpp <<'EOF'
#include <seal/seal.h>
#include <cstdio>
int main() {
  seal::EncryptionParameters parms(seal::scheme_type::bfv);
  parms.set_poly_modulus_degree(4096);
  parms.set_coeff_modulus(
      seal::CoeffModulus::BFVDefault(4096, seal::sec_level_type::tc128));
  parms.set_plain_modulus(40961);
  auto ctx = seal::SEALContext(parms, true, seal::sec_level_type::tc128);
  printf("SEAL_BFV_SMOKE_OK context_ok=%d\n", (int)(ctx.parameters_set()));
  return ctx.parameters_set() ? 0 : 1;
}
EOF
# include：源码头 + 构建树生成头（config.h）；链接：seal + zstd + zlib + pthread
c++ -std=c++17 -O2 \
    -I"$SEAL_SRC/native/src" -I"$OUT/native/src" \
    /tmp/seal_smoke.cpp -L"$OUT/lib" -lseal -lzstd -lz -pthread \
    -o /tmp/seal_smoke
/tmp/seal_smoke

echo "== 结论：SEAL aarch64 试编译通过 =="
