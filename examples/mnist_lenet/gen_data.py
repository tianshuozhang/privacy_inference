#!/usr/bin/env python3
"""MNIST LeNet 合成数据生成器（SecureComputeLib M1-6.1-8）。

MNIST 数据降级方案（NCS 无 MNIST 且外网封锁，任务书两层方案）：
  a) 本脚本：固定种子 numpy 生成 28x28 灰度伪随机图像 + 伪随机权重，
     导出二进制定点文件（供 examples/mnist_lenet/mnist_lenet 二进制加载）；
  b) 留 MNIST 加载接口：C++ 侧若存在真实 MNIST 导出文件（同格式）则优先
     加载——文件格式与合成数据一致，后续补真数据时无需改 C++ 代码。

==== 降级声明（如实）====
- M1 验收用**合成数据**：伪随机图像不是真实手写数字，"预测一致率"检验的是
  两方仿真 vs 明文计算的数值一致性（对拍语义），不是分类准确率；
- 网络为 LeNet 的 **fc 子链**（400→120→84→10 + ReLU）：M1 算子集只有
  matmul/relu/trunc——conv/pool 是 M2 任务（§6.3-4 im2col），接入后换全网络。

网络结构（LeNet fc 子链，conv/pool 前级见 README 注记）：
  flatten(400) -> fc(400,120) -> ReLU -> fc(120,84) -> ReLU -> fc(84,10)

文件格式（小端二进制，字段全部 uint32/uint64/int64——C++ 端无解析歧义）：
  文件头:  magic "SCLD" (4B) | num_images u32 | num_classes u32
  图像:    num_images * 400 * int64（定点 s=14 编码值）
  权重:    (400*120 + 120 + 120*84 + 84 + 84*10 + 10) * int64（fc 权重+偏置
           连排，浮点中间值直接按 2^14 定点舍入）

用法: python3 gen_data.py [输出目录]（默认本脚本所在目录）
"""

import os
import struct
import sys

import numpy as np

# 固定种子（离线可复现；与 C++ 端对拍的确定性前提）。
SEED = 0x53434C44  # "SCLD"
SCALE = 14  # 定点小数位（development-plan.md §2.1 s=14）
NUM_IMAGES = 64  # 生成图像数（M1 验收：前 10 张对拍打印）
FLAT_DIM = 400  # conv/pool 后展平维度（LeNet 标准 16*5*5；M1 直接以合成向量代替）
FC_DIMS = [(400, 120), (120, 84), (84, 10)]  # fc 子链
MAGIC = b"SCLD"


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.abspath(__file__))
    rng = np.random.default_rng(SEED)

    # ---- 伪随机图像（模拟 conv/pool 后的展平特征——M1 无 conv，输入即展平向量）----
    # 幅值域：|x| < 4（定点域内小幅值——fc 链乘加后仍处 headroom 域，
    # 与明文 oracle 的 int64 无环绕对拍前提一致，见 mnist_lenet.cc 数据域注记）。
    images = rng.uniform(-2.0, 2.0, size=(NUM_IMAGES, FLAT_DIM))

    # ---- 伪随机权重（fc 子链：W1(400x120) b1(120) W2(120x84) b2(84) W3(84x10) b3(10)）----
    weights = []
    for i, (fan_in, fan_out) in enumerate(FC_DIMS):
        # Xavier 式幅值（合成权重无训练语义，只保证数值域合理）：
        # |W| ~ 1/sqrt(fan_in) * 2；三层链积 < 2 * 2/sqrt(400) * ... 收敛。
        limit = 2.0 / np.sqrt(fan_in) * 2.0
        w = rng.uniform(-limit, limit, size=(fan_in, fan_out))
        b = rng.uniform(-0.1, 0.1, size=fan_out)
        weights.append((w, b))

    # ---- 定点编码（x_int = round(x_real * 2^s)；与 src/share/quantize.h 的
    # round-half-even 对齐——np.round 即 half-even）----
    def q(x: np.ndarray) -> np.ndarray:
        return np.round(x * (1 << SCALE)).astype(np.int64)

    images_q = q(images)

    # ---- 序列化（小端；布局见模块 docstring）----
    data_path = os.path.join(out_dir, "lennet_fc_data.bin")
    with open(data_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", NUM_IMAGES, FC_DIMS[-1][1]))
        f.write(images_q.astype("<i8").tobytes())
        for w, b in weights:
            f.write(q(w).astype("<i8").tobytes())
            f.write(q(b).astype("<i8").tobytes())

    n_weights = sum(fi * fo + fo for fi, fo in FC_DIMS)
    print(f"gen_data: wrote {data_path}")
    print(f"  images: {NUM_IMAGES} x {FLAT_DIM} (fixed-point s={SCALE})")
    print(f"  weights: {n_weights} values across {len(FC_DIMS)} fc layers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
