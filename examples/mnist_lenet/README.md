# MNIST LeNet 端到端示例（M1 fc 子链版）

**任务依据**：development-plan.md §6.1-8、§4.1（M1 LeNet/MNIST）。

## 降级声明（如实）

| 项 | M1 状态 | 后续 |
|---|---|---|
| 数据 | **合成**（`gen_data.py` 固定种子伪随机图像+权重；NCS 无 MNIST、外网封锁） | MNIST 真数据后续补（文件格式已兼容：同格式导出文件替换 `lennet_fc_data.bin` 即加载，C++ 无需改） |
| 网络 | LeNet **fc 子链**（400→120→84→10 + ReLU；M1 算子集只有 matmul/relu/trunc） | conv/pool M2 接入（§6.3-4 im2col）后换全网络 |
| LeNet 层次 | 按标准 LeNet fc 维度（任务书 shape 链） | legacy `Lenet.py` 的 fc 是 800→500→10 变体，差异记录于任务报告 |

合成数据下"预测一致率"检验的是**两方仿真 vs 明文计算的数值一致性**（对拍语义），非分类准确率。

## 运行（NCS）

```bash
# 1. 生成合成数据（固定种子，可复现）
~/envs/ppml/bin/python examples/mnist_lenet/gen_data.py

# 2. 构建（仓库 build 目录）后运行
./build/examples/mnist_lenet/mnist_lenet examples/mnist_lenet/lennet_fc_data.bin
```

输出：前 10 张的 protocol/plaintext argmax 比对 + 一致率 + 端到端时延/通信量（公开元数据，coding-standard §4.8）。

## 数据文件格式（`lennet_fc_data.bin`，小端）

```
"SCLD" (4B) | num_images u32 | num_classes u32
images:  num_images * 400 * int64   (定点 s=14)
fc1:     400*120 int64 (W1) + 120 int64 (b1)
fc2:     120*84 int64 (W2) + 84 int64 (b2)
fc3:     84*10 int64 (W3) + 10 int64 (b3)
```

MNIST 真数据迁移：预处理（归一化→conv/pool 前级或全网络展开）后按同格式导出即可。
