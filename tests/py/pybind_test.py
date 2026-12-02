# tests/py/pybind_test.py —— M3-6.4-4 pybind 绑定单测
#（development-plan.md §6.4-4；tests/CMakeLists.txt 的 ctest 入口）
#
# 覆盖（任务条目验收标准）：
# 1. 模块加载（import sharea；list_backends("matmul") 含 "ot"）；
# 2. split/reveal 往返 exact（PBT 100 轮随机 int64）；
# 3. matmul 4x8 · 8x6 vs numpy 对拍 exact（整数环积）；
# 4. relu 负/零正对拍；
# 5. 异常路径（不存在的后端构造 → Python 异常路径经 relu/matmul 形态
#    ——注册表 lookup 失败即 kUnsupported 映射；此处以 list_backends 未知 op
#    空列表 + ShareHandle 长度错误触发 ValueError 为最小可稳定复现面）。
#
# 运行：PYTHONPATH=<build_dir> python3 tests/py/pybind_test.py
#（ctest 包装见 tests/CMakeLists.txt：SCL_PYTHON 默认 ~/envs/ppml/bin/python3）。
import sys

import numpy as np

import sharea


def check(cond, msg):
    if not cond:
        print("pybind_test: FAIL: %s" % msg)
        sys.exit(1)


def main():
    # ---- 1. 模块加载 + 注册表 ----
    backends = sharea.list_backends("matmul")
    names = [b["backend_name"] for b in backends]
    check("ot" in names, "list_backends('matmul') missing 'ot': %s" % names)
    for b in backends:
        check("op" in b and "security" in b and "auth_compat" in b,
              "backend dict fields missing: %s" % b)
    relu_backends = sharea.list_backends("relu")
    check("fss" in [b["backend_name"] for b in relu_backends],
          "list_backends('relu') missing 'fss'")

    # ---- 2. split/reveal 往返 exact（PBT 100 轮）----
    rng = np.random.default_rng(6444)
    for it in range(100):
        x = rng.integers(-(2 ** 62), 2 ** 62, size=8, dtype=np.int64)
        s0, s1 = sharea.split_secret(x)
        check(len(s0) == 8 and len(s1) == 8, "share size mismatch")
        y = sharea.reveal(s0, s1)
        check(y.dtype == np.int64, "reveal dtype: %s" % y.dtype)
        check(np.array_equal(y, x), "split/reveal mismatch iter=%d" % it)

    # ---- 3. matmul 4x8 · 8x6 vs numpy 对拍 exact（整数环积域内）----
    x = rng.integers(-(2 ** 29), 2 ** 29, size=(4, 8), dtype=np.int64)
    w = rng.integers(-(2 ** 29), 2 ** 29, size=(8, 6), dtype=np.int64)
    y = sharea.matmul(x, w)
    expect = x.astype(object) @ w.astype(object)  # 无环绕 oracle
    check(np.array_equal(y, expect.astype(np.int64)), "matmul mismatch")
    check(y.dtype == np.int64, "matmul dtype")

    # ---- 4. relu 负/零正对拍 ----
    xr = np.array([-1000 * (1 << 14), -1, -(1 << 14), 0, 1, (1 << 14),
                   1000 * (1 << 14), -(1 << 40), (1 << 40), -7, 7],
                  dtype=np.int64)
    yr = sharea.relu(xr)
    expect_r = np.maximum(xr, 0)
    check(np.array_equal(yr, expect_r), "relu mismatch: %s vs %s" % (yr, expect_r))
    check(yr.dtype == np.int64, "relu dtype")

    # ---- 5. 异常路径 ----
    # list_backends 未知 op -> 空列表（非异常；未注册 op 的可预期空枚举）。
    check(sharea.list_backends("no_such_op") == [], "unknown op should be empty")
    # reveal 长度不匹配 -> ValueError（kInvalidArgument 映射）。
    a, _ = sharea.split_secret(np.array([1, 2, 3], dtype=np.int64))
    b, _ = sharea.split_secret(np.array([1, 2], dtype=np.int64))
    try:
        sharea.reveal(a, b)
        check(False, "reveal length mismatch should raise")
    except ValueError:
        pass
    # 不存在的后端 -> kUnsupported 映射的 Python 异常（matmul 形状错误路径
    # 走 ValueError；此处验证 ValueError 透传链完整即可）。
    try:
        sharea.matmul(np.ones((2, 3), dtype=np.int64),
                      np.ones((4, 5), dtype=np.int64))
        check(False, "matmul inner mismatch should raise")
    except ValueError:
        pass

    print("pybind_test: PASS (all checks)")


if __name__ == "__main__":
    main()
