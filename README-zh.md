# 作业 2 · MiniTorch 深度学习框架

[英文原版](README.md) · [课程起始代码](https://github.com/llmsystem/llmsys_hw2)

本次作业的目标是用 Python 实现一个基础的深度学习框架 MiniTorch，让它支持张量运算和自动微分。你将用这个框架搭建一个简单的前馈神经网络，完成句子情感分类任务，并实现训练和评估流程。

| 任务 | 分值 | 需要补全的文件 | 代码标记 |
|---|---:|---|---|
| 第 1 题 · 自动微分 | 40 | [minitorch/autodiff.py](minitorch/autodiff.py) | `HW2_1` |
| 第 2 题 · 神经网络架构 | 30 | [project/run_sentiment.py](project/run_sentiment.py) | `HW2_2` |
| 第 3 题 · 训练与评估 | 30 | [project/run_sentiment.py](project/run_sentiment.py) | `HW2_3` |

**训练目标**为 SST-2 最佳验证集准确率达到 **75% 或以上**。请报告训练和验证结果。

## 环境配置

请使用 **Python 3.12 或更高版本**。任选一条命令检查版本。

```bash
python --version
python3 --version
```

建议使用虚拟环境隔离作业依赖，避免影响系统中的其他项目。课程推荐轻量易用的 [uv](https://docs.astral.sh/uv/getting-started)，它支持为每个环境指定 Python 版本。也可以使用 Conda。

> 中文版说明：以下命令沿用原版的 Bash 环境。若已下载仓库，请跳过克隆步骤。安装依赖、编译、测试和训练时，请在 `llmsys_hw2` 根目录执行命令。尖括号中的内容需要替换为实际名称或路径。

### 1. 创建并激活虚拟环境

使用 uv 或 Conda，任选一种。

```bash
# uv
uv venv --python=3.12
source .venv/bin/activate
```

```bash
# Conda（若使用集群的环境模块，请先加载 Conda）
# module load anaconda3/2024.10-1
conda create -n <env_name> python=3.12
conda activate <env_name>
```

### 2. 下载起始代码并安装依赖

```bash
git clone https://github.com/llmsystem/llmsys_hw2.git
cd llmsys_hw2
```

如果在 PSC 上运行，请在安装依赖前加载 CUDA 模块。

```bash
module load cuda/12.4.0
```

按所选环境执行对应的安装命令。

```bash
# uv
uv pip install -r requirements.txt
uv pip install -Ue .
```

```bash
# Conda 环境中的 pip
pip install -r requirements.txt
pip install -Ue .
```

### 3. 验证安装

运行以下命令，确认 Python 可以导入 MiniTorch。

```bash
python -c "import minitorch; print('Success: minitorch is installed correctly');" 2>/dev/null || echo "Error: Failed to import minitorch. Please check your installation."
```

## 代码目录

```text
minitorch/                  # MiniTorch 框架源码
    autodiff.py             # 自动微分（第 1 题）
project/
    run_sentiment.py        # 情感分类网络、训练与评估（第 2、3 题）
tests/
    test_tensor_autodiff.py # 自动微分测试
    test_neural_network.py  # 神经网络测试
```

## 迁移并编译 CUDA 核函数

开始 HW2 前，请将 HW1 已完成的 `src/combine.cu` 复制到 HW2 的同一相对路径。以下两种方式任选其一。

**手动迁移**：复制文件后，执行以下命令编译 CUDA 核函数。

```bash
mkdir -p minitorch/cuda_kernels
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
```

**自动迁移**：使用作业提供的 [migrate_kernel.py](migrate_kernel.py) 完成复制和编译。

```bash
python migrate_kernel.py --hw1-dir <hw1 path> --hw2-dir <hw2 path>
```

如果两个作业目录是同级目录，且当前位于 `llmsys_hw2`，可以直接使用以下命令。

```bash
python migrate_kernel.py --hw1-dir ../llmsys_hw1 --hw2-dir .
```

## 第 1 题 · 自动微分（40 分）

框架已经在各算子的 `minitorch.Function.backward` 中实现了局部求导规则。你需要实现两个核心函数，负责遍历计算图并传递梯度。

请在 [minitorch/autodiff.py](minitorch/autodiff.py) 中补全 `BEGIN HW2_1` 与 `END HW2_1` 之间的代码。**动手前，请先阅读 `class Variable(Protocol)` 定义的接口。**

### 1. 实现拓扑排序

`topological_sort` 应返回计算图中非常量节点的**逆拓扑序**，从最终输出开始，逐步走向输入。

- 从输出节点出发，沿 `parents` 做后序深度优先搜索（DFS）。
- 访问完当前节点依赖的所有节点后，将当前节点插入结果列表的开头。

```python
def topological_sort(variable: Variable) -> Iterable[Variable]:
    """返回从输出端开始的逆拓扑序。"""
    ...
```

### 2. 实现反向传播

`backpropagate` 沿计算图反向传播，计算各个叶子节点的导数。

- 按照 `topological_sort` 返回的顺序遍历节点。
- 对叶子节点，累积它的导数。
- 对其他节点，应用链式法则，将梯度贡献传递给各个输入。

```python
def backpropagate(variable: Variable, deriv: Any) -> None:
    """执行反向传播，将计算出的导数累积到叶子节点。"""
    ...
```

### 3. 检查实现

实现完成后，应能通过 [自动微分测试](tests/test_tensor_autodiff.py)。

```bash
python -m pytest -l -v -k "autodiff"
```

## 第 2 题 · 神经网络架构（30 分）

请先阅读 [project/run_sentiment.py](project/run_sentiment.py) 中的注释，再补全 `BEGIN HW2_2` 与 `END HW2_2` 之间的代码。

### 1. 实现 Linear 线性层

补全 `Linear` 的初始化和前向传播方法。权重为形状 `(in_size, out_size)` 的二维矩阵，偏置为形状 `(out_size,)` 的一维向量。

- 使用 `RParam` 创建可学习参数。
- 可以使用 MiniTorch 张量的 `view` 方法调整形状。

```python
class Linear(minitorch.Module):
    def __init__(self, in_size, out_size):
        ...

    def forward(self, x):
        ...
```

### 2. 实现 Network 网络类

补全 `Network` 的初始化和前向传播方法，为 SST-2 句子情感分类构建多层感知机（MLP）。

1. 沿句子长度维度对词向量取平均。
2. 通过第一个线性层映射到 `hidden_dim`，依次应用 ReLU 和 Dropout。
3. 通过第二个线性层映射到输出维度。
4. 应用 Sigmoid，得到每个样本的预测概率。

可使用 `minitorch.nn.dropout` 和张量的 `relu()` 方法。

> 中文版源码核对：英文说明将输出维度写作类别数 `C`。本仓库的二分类实现要求第二层为 `hidden_dim → 1`，经过 Sigmoid 后将输出整理为 `(batch,)`。每个样本只输出一个正类概率。

```python
class Network(minitorch.Module):
    def __init__(
        self,
        embedding_dim=50,
        hidden_dim=32,
        dropout_prob=0.5,
    ):
        ...

    def forward(self, embeddings):
        """输入形状为 [批大小, 句子长度, 词向量维度]。"""
        ...
```

### 3. 检查实现

分别运行线性层和完整网络的[测试](tests/test_neural_network.py)。

```bash
python -m pytest -l -v -k "linear"
python -m pytest -l -v -k "network"
```

## 第 3 题 · 训练与评估（30 分）

在 [project/run_sentiment.py](project/run_sentiment.py) 中补全 `BEGIN HW2_3` 与 `END HW2_3` 之间的代码，训练并评估上一题实现的 MLP。

### 1. 实现二元交叉熵损失

使用二元交叉熵（Binary Cross Entropy，BCE）衡量预测概率与真实标签之间的差异，并对批次内的样本取平均。请先阅读函数注释。

> 中文版源码核对：英文 README 示例使用 `cross_entropy_loss`，实际待实现的函数名为 `binary_cross_entropy_loss`。输入 `out` 已经过 Sigmoid，`y` 为 0/1 标签，两者形状均为 `(batch_size,)`。源码注释中的 “log softmax” 容易引起误解，BCE 需要计算 `log(out)` 和 `log(1 - out)`，无需再做 Softmax。

```python
def binary_cross_entropy_loss(out, y):
    ...
```

### 2. 实现训练循环

请仔细阅读注释，补全训练和验证代码。**强烈建议使用 `default_log_fn` 输出验证集准确率，自动评分程序会读取这些输出。**

```python
class SentenceSentimentTrain:
    """句子情感分类训练器。"""
    # 在现有 train 方法中补全训练和验证逻辑，保留原方法签名。
    ...
```

### 3. 训练网络

在 SST-2（Stanford Sentiment Treebank）数据集上训练网络，并报告训练和验证结果。

```bash
bash run_sentiment.sh
```

最佳验证集准确率应达到 **75% 或以上**。首次训练前需要下载 GloVe 词向量文件，可能需要一些时间。

## 提交

将整个 `llmsys_hw2` 目录压缩为 ZIP 文件并提交到 Canvas。自动评分系统会编译代码，并使用未公开的测试用例评分。

## 常见问题

### 1. 验证集准确率达不到 75%，怎么办？

`run_sentiment.py` 中提供了默认超参数。也可以尝试其他配置，例如使用 SGD 或调整学习率。如果仍然无法达到目标，可以在答疑时间（Office Hours）与助教一起排查。

### 2. 自动微分实现看起来正确，为什么测试仍然失败？

请重新检查 `Variable` 协议和计算图结构。重点核对拓扑排序的遍历顺序，以及反向传播时是否正确处理了叶子节点。

### 3. 训练耗时很长，正常吗？

CPU 训练可能较慢，尤其是第一个 Epoch。如果每个 Epoch 超过 30 分钟，请检查实现中是否存在效率问题，或在答疑时间寻求帮助。
