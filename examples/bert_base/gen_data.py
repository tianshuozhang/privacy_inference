#!/usr/bin/env python3
"""BERT-base 端到端示例合成数据生成器（SecureComputeLib M3-6.4-5）。

NCS 无 HuggingFace 且外网封锁（无法取 BERT 预训练权重），本脚本用固定种子
numpy 生成**合成 BERT-mini 权重**（如实声明：合成权重非预训练——检验的是
两方仿真 vs 明文同链前向的数值一致性（对拍语义），非语言模型能力）。

网络形态（BERT-mini，与 bert_base.cc 的层链严格一致）：
  - vocab = 1000（缩小声明——真实 BERT 词表 30522，NCS 无 HF 无法取真表）；
  - hidden = 768（BERT-base 同宽）；
  - 层数 = 2（BERT-base 12 层的缩小——两层足够验证层链 scale 语义）；
  - tokens M = 8（单句 8 token）；
  - 每层：W1（attention 前 LN 投影）/Wq/Wk/Wv（attention QKV 投影）/
    W2（FFN 前 LN 投影）（均 768×768）、γ1/β1、γ2/β2（两处 LayerNorm）；
  - 输出投影 W_out（768×1000）；
  - token embedding 表 T（1000×768）。

分布（合成声明）：
  - T：N(0, 0.1)；
  - W1/Wq/Wk/Wv/W2/W_out：N(0, 0.05)；
  - γ：Uniform(0.9, 1.1)；β：N(0, 0.02)；
  - token ids：固定 8 个（确定性，非随机——对拍可复现）。

文件格式（float64 little-endian 二进制，行主序；data/ 目录，不入库——
先跑本脚本再构建运行 bert_base）：
  data/embed.bin      T（1000×768 float64 行主序）
  data/tokens.bin     token ids（8 × uint64 little-endian）
  每层 l（0..1）：
  data/l{l}_w1.bin    768×768 float64
  data/l{l}_wq.bin    768×768 float64（attention Q 投影）
  data/l{l}_wk.bin    768×768 float64（attention K 投影）
  data/l{l}_wv.bin    768×768 float64（attention V 投影）
  data/l{l}_w2.bin    768×768 float64
  data/l{l}_g1.bin    768 float64（γ1）
  data/l{}_b1.bin     768 float64（β1）
  data/l{}_g2.bin     768 float64（γ2）
  data/l{}_b2.bin     768 float64（β2）
  data/w_out.bin      768×1000 float64

用法: python3 gen_data.py [输出目录]（默认 <脚本目录>/data）
"""

import os
import sys

import numpy as np

SEED = 20261202  # 固定种子（可复现）
VOCAB = 1000
HIDDEN = 768
NUM_LAYERS = 2
NUM_TOKENS = 8
SCALE = 14  # 定点 scale（与 bert_base.cc 的 kScale 一致；文件存 float64，C++ 侧编码）


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    def write(path, arr):
        # float64 little-endian、行主序（C 连续展平）
        arr = np.ascontiguousarray(arr, dtype="<f8")
        with open(os.path.join(out_dir, path), "wb") as f:
            f.write(arr.tobytes())

    # ---- embedding 表 T（1000×768，N(0, 0.1)）----
    T = rng.normal(0.0, np.sqrt(0.1), size=(VOCAB, HIDDEN))
    write("embed.bin", T)

    # ---- token ids（固定 8 个：确定性）----
    tokens = np.array([3, 17, 42, 108, 256, 512, 731, 999], dtype="<u8")
    with open(os.path.join(out_dir, "tokens.bin"), "wb") as f:
        f.write(tokens.tobytes())

    # ---- 每层权重（2 层）----
    for l in range(NUM_LAYERS):
        w1 = rng.normal(0.0, np.sqrt(0.05), size=(HIDDEN, HIDDEN))
        wq = rng.normal(0.0, np.sqrt(0.05), size=(HIDDEN, HIDDEN))
        wk = rng.normal(0.0, np.sqrt(0.05), size=(HIDDEN, HIDDEN))
        wv = rng.normal(0.0, np.sqrt(0.05), size=(HIDDEN, HIDDEN))
        w2 = rng.normal(0.0, np.sqrt(0.05), size=(HIDDEN, HIDDEN))
        g1 = rng.uniform(0.9, 1.1, size=HIDDEN)
        b1 = rng.normal(0.0, 0.02, size=HIDDEN)
        g2 = rng.uniform(0.9, 1.1, size=HIDDEN)
        b2 = rng.normal(0.0, 0.02, size=HIDDEN)
        write(f"l{l}_w1.bin", w1)
        write(f"l{l}_wq.bin", wq)
        write(f"l{l}_wk.bin", wk)
        write(f"l{l}_wv.bin", wv)
        write(f"l{l}_w2.bin", w2)
        write(f"l{l}_g1.bin", g1)
        write(f"l{l}_b1.bin", b1)
        write(f"l{l}_g2.bin", g2)
        write(f"l{l}_b2.bin", b2)

    # ---- 输出投影 W_out（768×1000）----
    w_out = rng.normal(0.0, np.sqrt(0.05), size=(HIDDEN, VOCAB))
    write("w_out.bin", w_out)

    print(f"gen_data: wrote synthetic BERT-mini weights to {out_dir}")
    print(f"  vocab={VOCAB} hidden={HIDDEN} layers={NUM_LAYERS} tokens={NUM_TOKENS}")
    print(f"  NOTE: synthetic weights (seed {SEED}), NOT pretrained "
          "(no HuggingFace on NCS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
