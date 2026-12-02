#!/usr/bin/env bash
# build-wheel-ncs.sh —— aarch64 wheel 构建流程（M5-6.6-3；NCS 实测版）。
# 产出：dist/libsharea-0.1.0-py3-none-any.whl（含 aarch64 .so——
# 正式 manylinux 合规（auditwheel repair）为发布流程项：NCS 华为内网
# 无 auditwheel，记 debt（NOTICE/PROGRESS 口径：现以 py3-none-any 标记
# + 平台 README 声明分发）。
# 前置：~/envs/ppml（pybind11+wheel 已装）。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=~/envs/ppml/bin/python3
PYB_DIR=$($PY -m pybind11 --cmakedir)

# 1) 构建 sharea 模块（不带 he/legacy/bench/test）。
cmake -S . -B build-wheel -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$PYB_DIR" >/dev/null
cmake --build build-wheel --target sharea -j "$(nproc)" >/dev/null

# 2) staging（setup.py 的 package_data 收 .so——NCS 实测坑：
#    缺 package_data 声明时 pip wheel 静默丢 .so）。
STG=build-wheel/py-pkg/libsharea
rm -rf build-wheel/py-pkg dist && mkdir -p "$STG"
cp build-wheel/sharea.cpython-*-aarch64-linux-gnu.so "$STG/"
cat > "$STG/__init__.py" <<'EOF'
"""libsharea Python bindings (aarch64 wheel build)."""
from .sharea import *  # noqa: F401,F403
EOF
cat > build-wheel/py-pkg/setup.py <<'EOF'
from setuptools import setup
setup(name="libsharea", version="0.1.0", packages=["libsharea"],
      package_data={"libsharea": ["*.so"]}, include_package_data=True)
EOF

# 3) 打 wheel + 安装验证。
$PY -m pip wheel build-wheel/py-pkg --no-deps -w dist/ >/dev/null
$PY -m pip install --force-reinstall --no-deps dist/libsharea-0.1.0-*.whl >/dev/null
$PY -c 'import libsharea; print("wheel import OK")'
ls -la dist/
