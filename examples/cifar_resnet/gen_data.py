#!/usr/bin/env python3
"""CIFAR-10 ResNet-18 合成数据生成器（SecureComputeLib M2-6.3-7）。

NCS 无 PyTorch/libtorch 且无 CIFAR 真数据（外网封锁），本脚本用固定种子
numpy 生成合成 CIFAR-10 格式图像（3x32x32）+ 合成 ResNet-18 权重，
导出定点二进制文件供 examples/cifar_resnet/cifar_resnet 二进制加载。

==== 简化声明（如实，PROGRESS 债务登记）====
- 数据降级：合成随机图像（非真实 CIFAR-10），"预测一致率"检验的是
  两方仿真 vs 明文计算的数值一致性（对拍语义），非分类准确率；
- 权重降级：合成伪随机权重（固定种子 numpy 生成，Xavier 式幅值），
  非训练所得——legacy/training/models/Resnet18.py 的结构作权重 shape
  参考，但 NCS 无 PyTorch 无法导出训练权重（M2 用合成权重，如实声明）；
- 网络简化（CIFAR 版 ResNet-18，32x32 适配）：
  * conv1: 3x3 s1 pad1（非标准 ImageNet 的 7x7 s2——CIFAR 32x32 用 3x3
    更合适，He et al. CIFAR-10 ResNet 的标准做法）；
  * 无 BatchNorm（BN 需 running mean/var 的安全协议——M3 范围）；
    bias 直接并入 conv 权重的 bias 参数；
  * MaxPool 用 AvgPool 替代（M2 的 GC 比较后端已就绪但 MaxPool kernel
    未封装为 ops 壳——AvgPool 是纯 share 代数，pool.h 已实现）；
    精度差异如实标注；
  * BasicBlock: conv3x3→ReLU→conv3x3→shortcut(add)→ReLU；
    downsample shortcut 用 1x1 conv（stride 匹配）；
  * 4 个 stage：layer1(64, stride1) x2 blocks、layer2(128, stride2) x2、
    layer3(256, stride2) x2、layer4(512, stride2) x2；
  * avgpool 4x4（32→8→4→2→1 after 4 stride-2 stages——CIFAR 尺寸链：
    32→32(layer1)→16(layer2)→8(layer3)→4(layer4)→1(avgpool4x4)）；
  * fc 512→10。

  **进一步简化（NCS 无 GPU，完整 ResNet-18 两方仿真慢）**：
  本 gen_data 产出完整 ResNet-18 权重，但 cifar_resnet.cc 默认跑**缩小版**
  （batch=1，可选 --full 跑完整网络——完整网络可能很慢）。
  缩小版 = 只跑 conv1 + layer1(1 block) + avgpool + fc（验证全链通）。

文件格式（小端二进制）：
  头: magic "SCRS" (4B) | version u32 | num_images u32 | num_classes u32
  图像: num_images * 3 * 32 * 32 * int64（定点 s=14）
  权重: 按 ResNet-18 层序连排，每层 (W_data int64[] | bias int64[])
  （层数/shape 元数据由 C++ 端硬编码——与 gen_data 同步）

用法: python3 gen_data.py [输出目录]（默认本脚本所在目录）
"""

import os
import struct
import sys

import numpy as np

SEED = 0x53435253  # "SCRS"
SCALE = 14
NUM_IMAGES = 16  # 合成图像数（对拍前 N 张）
MAGIC = b"SCRS"

# CIFAR-10 ResNet-18 网络参数
IMG_C, IMG_H, IMG_W = 3, 32, 32
NUM_CLASSES = 10

# ResNet-18 层定义：(name, in_c, out_c, k_h, k_w, stride, pad, has_bias)
# 顺序与 C++ 端硬编码一致。
# conv1: 3->64, 3x3, s1, p1
# layer1: 2 x BasicBlock(64, 64, stride=1)
#   block0: conv1(64,64,3x3,s1,p1) + conv2(64,64,3x3,s1,p1) + shortcut(identity)
#   block1: same
# layer2: 2 x BasicBlock(64->128, stride=2)
#   block0: conv1(64,128,3x3,s2,p1) + conv2(128,128,3x3,s1,p1) + shortcut(1x1,s2)
#   block1: conv1(128,128,3x3,s1,p1) + conv2(128,128,3x3,s1,p1) + shortcut(identity)
# layer3: 2 x BasicBlock(128->256, stride=2)
#   block0: conv1(128,256,3x3,s2,p1) + conv2(256,256,3x3,s1,p1) + shortcut(1x1,s2)
#   block1: conv1(256,256,3x3,s1,p1) + conv2(256,256,3x3,s1,p1) + shortcut(identity)
# layer4: 2 x BasicBlock(256->512, stride=2)
#   block0: conv1(256,512,3x3,s2,p1) + conv2(512,512,3x3,s1,p1) + shortcut(1x1,s2)
#   block1: conv1(512,512,3x3,s1,p1) + conv2(512,512,3x3,s1,p1) + shortcut(identity)
# avgpool 4x4
# fc: 512->10


def xavier_weight(rng, fan_in, shape):
    """Xavier 式初始化（合成权重无训练语义，保证数值域合理）。"""
    limit = np.sqrt(2.0 / fan_in)
    return rng.uniform(-limit, limit, size=shape)


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.abspath(__file__))
    rng = np.random.default_rng(SEED)

    # ---- 合成图像（3x32x32，幅值 [-2, 2) 定点域内小幅值）----
    images = rng.uniform(-2.0, 2.0, size=(NUM_IMAGES, IMG_C, IMG_H, IMG_W))

    # ---- ResNet-18 权重（按层序）----
    # 每层: (name, fan_in_for_xavier, weight_shape_tuple, bias_len)
    # weight_shape: (out_c, in_c, k_h, k_w) for conv; (out_f, in_f) for fc
    layers = []

    # conv1: 3->64, 3x3
    layers.append(("conv1", 3*9, (64, 3, 3, 3), 64))

    # layer1: 2 blocks, 64->64, stride=1
    for b in range(2):
        layers.append((f"l1_b{b}_c1", 64*9, (64, 64, 3, 3), 64))
        layers.append((f"l1_b{b}_c2", 64*9, (64, 64, 3, 3), 64))
        # shortcut: identity (no conv for stride=1, same channels)

    # layer2: 2 blocks, 64->128, block0 stride=2
    layers.append(("l2_b0_c1", 64*9, (128, 64, 3, 3), 128))
    layers.append(("l2_b0_c2", 128*9, (128, 128, 3, 3), 128))
    layers.append(("l2_b0_sc", 64, (128, 64, 1, 1), 128))  # shortcut 1x1
    layers.append(("l2_b1_c1", 128*9, (128, 128, 3, 3), 128))
    layers.append(("l2_b1_c2", 128*9, (128, 128, 3, 3), 128))

    # layer3: 2 blocks, 128->256, block0 stride=2
    layers.append(("l3_b0_c1", 128*9, (256, 128, 3, 3), 256))
    layers.append(("l3_b0_c2", 256*9, (256, 256, 3, 3), 256))
    layers.append(("l3_b0_sc", 128, (256, 128, 1, 1), 256))
    layers.append(("l3_b1_c1", 256*9, (256, 256, 3, 3), 256))
    layers.append(("l3_b1_c2", 256*9, (256, 256, 3, 3), 256))

    # layer4: 2 blocks, 256->512, block0 stride=2
    layers.append(("l4_b0_c1", 256*9, (512, 256, 3, 3), 512))
    layers.append(("l4_b0_c2", 512*9, (512, 512, 3, 3), 512))
    layers.append(("l4_b0_sc", 256, (512, 256, 1, 1), 512))
    layers.append(("l4_b1_c1", 512*9, (512, 512, 3, 3), 512))
    layers.append(("l4_b1_c2", 512*9, (512, 512, 3, 3), 512))

    # fc: 512->10
    layers.append(("fc", 512, (10, 512), 10))

    # ---- 定点编码 ----
    def q(x):
        return np.round(x * (1 << SCALE)).astype(np.int64)

    images_q = q(images)

    # ---- 序列化 ----
    data_path = os.path.join(out_dir, "cifar_resnet_data.bin")
    with open(data_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", 1, NUM_IMAGES, NUM_CLASSES))
        f.write(images_q.astype("<i8").tobytes())
        for name, fan_in, w_shape, bias_len in layers:
            w = xavier_weight(rng, fan_in, w_shape)
            b = rng.uniform(-0.05, 0.05, size=bias_len)
            f.write(q(w).astype("<i8").tobytes())
            f.write(q(b).astype("<i8").tobytes())

    n_w = sum(int(np.prod(s)) + bl for _, _, s, bl in layers)
    print(f"gen_data: wrote {data_path}")
    print(f"  images: {NUM_IMAGES} x {IMG_C}x{IMG_H}x{IMG_W} (fixed-point s={SCALE})")
    print(f"  layers: {len(layers)} ({n_w} weight+bias values)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
