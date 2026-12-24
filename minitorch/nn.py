from typing import Tuple

from . import operators
from .autodiff import Context
from .tensor import Tensor
from .tensor_functions import Function, rand, tensor
import numpy as np

def tile(input: Tensor, kernel: Tuple[int, int]) -> Tuple[Tensor, int, int]:
    """
    调整图像张量的形状，以便执行二维池化。

    参数：
        input：批大小 × 通道数 × 高度 × 宽度
        kernel：池化窗口的高度 × 宽度

    返回值：
        返回形状为批大小 × 通道数 × 新高度 × 新宽度 ×（窗口高度 × 窗口宽度）的张量，以及新高度和新宽度。
    """

    batch, channel, height, width = input.shape
    kh, kw = kernel
    assert height % kh == 0
    assert width % kw == 0
    new_width = width // kw
    new_height = height // kh

    x = input.contiguous().view(batch, channel, new_height, kh, new_width, kw)
    x = x.permute(0, 1, 2, 4, 3, 5).contiguous()
    x = x.view(batch, channel, new_height, new_width, kh * kw)
    return x, new_height, new_width


def avgpool2d(input: Tensor, kernel: Tuple[int, int]) -> Tensor:
    """
    对不重叠的窗口执行二维平均池化。

    参数：
        input：批大小 × 通道数 × 高度 × 宽度
        kernel：池化窗口的高度 × 宽度

    返回值：
        池化后的张量
    """
    batch, channel, height, width = input.shape
    x, new_height, new_width = tile(input, kernel)
    return x.mean(dim=4).view(batch, channel, new_height, new_width)


from .tensor_ops import SimpleOps
max_reduce = SimpleOps.reduce(operators.max, -1e9)



def argmax(input: Tensor, dim: int) -> Tensor:
    """
    用 0 和 1 组成的掩码张量标记最大值的位置。

    参数：
        input：输入张量
        dim：查找最大值位置的维度


    返回值：
        :class:`Tensor`：沿 dim 维度，最大值所在位置为 1，其余位置为 0

    """
    out = max_reduce(input, dim)
    return out == input


class Max(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: Tensor) -> Tensor:
        "max 的前向传播沿指定维度取最大值"
        out = max_reduce(input, int(dim.item()))
        ctx.save_for_backward(input, out)
        return out

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        "max 的反向传播使用上面的 argmax 确定梯度传递的位置"
        input, out = ctx.saved_values
        return (out == input) * grad_output, 0.0

        
def max(input: Tensor, dim: int) -> Tensor:
    return Max.apply(input, input._ensure_tensor(dim))


def softmax(input: Tensor, dim: int) -> Tensor:
    r"""
    计算输入张量的 softmax。



    $z_i = \frac{e^{x_i}}{\sum_i e^{x_i}}$

    参数：
        input：输入张量
        dim：计算 softmax 的维度

    返回值：
        softmax 结果张量
    """
    e = input.exp()
    partition = e.sum(dim=dim)
    return e / partition


def logsoftmax(input: Tensor, dim: int) -> Tensor:
    r"""
    计算输入张量的 softmax 的对数。

    $z_i = x_i - \log \sum_i e^{x_i}$

    参见 https://en.wikipedia.org/wiki/LogSumExp#log-sum-exp_trick_for_log-domain_calculations

    参数：
        input：输入张量
        dim：计算 log-softmax 的维度

    返回值：
         log-softmax 结果张量
    """
    e = input
    mx = Max.apply(e, tensor([dim]))
    lse = (e - mx).exp().sum(dim=dim).log() + mx
    return e - lse


def maxpool2d(input: Tensor, kernel: Tuple[int, int]) -> Tensor:
    """
    对不重叠的窗口执行二维最大池化。

    参数：
        input：批大小 × 通道数 × 高度 × 宽度
        kernel：池化窗口的高度 × 宽度

    返回值：
        Tensor：池化后的张量
    """
    batch, channel, height, width = input.shape
    x, new_height, new_width = tile(input, kernel)
    return max(x, 4).view(batch, channel, new_height, new_width)


def dropout(input: Tensor, rate: float, ignore: bool = False) -> Tensor:
    """
    根据随机噪声将部分位置的值置零。

    参数：
        input：输入张量
        rate：每个位置被丢弃的概率，取值范围为 [0, 1)
        ignore：为真时跳过 Dropout，直接返回输入

    返回值：
        随机将部分位置置零后的张量
    """
    if ignore:
        return input
    r = rand(input.shape, backend=input.backend)
    drop = rate < r
    return input * drop


def layer_norm(input: Tensor, eps: float = 1e-5) -> Tensor:
    """
    根据随机噪声将部分位置的值置零。

    参数：
        input：输入张量
        rate：每个位置被丢弃的概率，取值范围为 [0, 1)
        ignore：为真时跳过 Dropout，直接返回输入

    返回值：
        随机将部分位置置零后的张量
    """
    
    # 沿最后一个维度（特征维度）计算均值和方差
    batch, channel, height, width = input.shape
    
    mean = input.mean(dim=4).view(batch, channel, height, width)
    variance = input.var(dim=4).view(batch, channel, height, width)
    
    input_normalized = (input - mean) / (variance + eps)
    return input_normalized
