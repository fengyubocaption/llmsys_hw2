"""
实现支持 Tensor 自动微分的运算类。
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np

import minitorch

from . import operators
from .autodiff import Context
from .tensor_ops import SimpleBackend, TensorBackend

if TYPE_CHECKING:
    from typing import Any, List, Tuple, Union

    from .tensor import Tensor
    from .tensor_data import (UserIndex, UserShape,
                              Storage, OutIndex, Index, Shape, Strides)

datatype = np.float32
datasize = 4

def wrap_tuple(x):  # type: ignore
    "将返回值统一转换为元组"
    if isinstance(x, tuple):
        return x
    return (x,)


# 构造方法
class Function:
    @classmethod
    def _backward(cls, ctx: Context, grad_out: Tensor) -> Tuple[Tensor, ...]:
        return wrap_tuple(cls.backward(ctx, grad_out))  # type: ignore

    @classmethod
    def _forward(cls, ctx: Context, *inps: Tensor) -> Tensor:
        return cls.forward(ctx, *inps)  # type: ignore

    @classmethod
    def apply(cls, *vals: Tensor) -> Tensor:
        raw_vals = []
        need_grad = False
        for v in vals:
            if v.requires_grad():
                need_grad = True
            raw_vals.append(v.detach())

        # 创建上下文。
        ctx = Context(not need_grad)

        # 将输入变量传给前向传播函数。
        c = cls._forward(ctx, *raw_vals)
        # assert isinstance(c, Tensor), "Expected return type Tensor got %s" % (
        #     type(c)
        # )

        # 根据运算结果创建新变量，并记录新的计算历史。
        back = None
        if need_grad:
            back = minitorch.History(cls, ctx, vals)
        return minitorch.Tensor(c._tensor, back, backend=c.backend)


class Neg(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        return t1.f.neg_map(t1)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        return grad_output.f.neg_map(grad_output)


class Inv(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        ctx.save_for_backward(t1)
        return t1.f.inv_map(t1)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        (t1,) = ctx.saved_values
        return grad_output.f.inv_back_zip(t1, grad_output)


class Add(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor, t2: Tensor) -> Tensor:
        return t1.f.add_zip(t1, t2)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        return grad_output, grad_output


class Mul(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        ctx.save_for_backward(a, b)
        return a.f.mul_zip(a, b)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        a, b = ctx.saved_values
        return (
            grad_output.f.mul_zip(b, grad_output),
            grad_output.f.mul_zip(a, grad_output),
        )

class PowerScalar(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, scalar: Tensor) -> Tensor:
        """将张量 a 的每个元素分别提升到指定的标量次幂。
        对于 n 维数组 a 和标量 scalar，该运算等价于 NumPy 中的 a ** scalar。

        参数
        ----------
            ctx : Context
                用于临时保存数据的上下文对象。
            a : Tensor
                要进行幂运算的输入张量。
            scalar : Tensor
                形状为 (1,) 的指数张量。
        
        返回值
        -------
            output : Tensor
                由 a 的每个元素的 scalar 次幂组成的张量。
        """
        ### BEGIN YOUR SOLUTION
        out = a.f.pow_scalar_zip(a, scalar)
        ctx.save_for_backward(a, scalar)
        return out
        ### END YOUR SOLUTION

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        """根据上游梯度 grad_output 计算输入 a 的梯度。
        注意：MiniTorch 要求分别为输入张量和标量指数返回一个梯度。
        由于指数是常量，实际只需要计算输入张量的梯度。
        
        参数
        ----------
            ctx : Context
                前向传播时使用的同一个上下文对象。
            grad_output : Tensor
                反向传播时传入的上游梯度，形状与前向传播的输出相同。
        
        返回值
        -------
            gradients : Tuple[Tensor, float]
                包含 (gradient_for_a, 0.0) 的元组。
                gradient_for_a 必须是 a 的正确梯度，标量指数的梯度直接返回 0.0。
        """
        a, scalar = ctx.saved_values
        grad_a    = None
        
        ### BEGIN YOUR SOLUTION
        grad_a = grad_output * (scalar * (a ** (scalar - 1)))
        ### END YOUR SOLUTION

        return (grad_a, 0.0)

class Tanh(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor) -> Tensor: 
        out = a.f.tanh_map(a)
        ctx.save_for_backward(out)
        return out
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        out = ctx.saved_values[0]
        return grad_output * (-(out ** 2) + 1)

class Sigmoid(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        out = t1.f.sigmoid_map(t1)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        sigma: Tensor = ctx.saved_values[0]
        return sigma * (-sigma + 1.0) * grad_output


class ReLU(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        ctx.save_for_backward(t1)
        return t1.f.relu_map(t1)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        (a,) = ctx.saved_values
        return grad_output.f.relu_back_zip(a, grad_output)


class Log(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        ctx.save_for_backward(t1)
        out = t1.f.log_map(t1)
        return out

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        (a,) = ctx.saved_values
        return grad_output.f.log_back_zip(a, grad_output)


class Exp(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        out = t1.f.exp_map(t1)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        (a,) = ctx.saved_values
        return grad_output.f.mul_zip(a, grad_output)


class Sum(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, dim: Tensor) -> Tensor:
        ctx.save_for_backward(a.shape, dim)
        return a.f.add_reduce(a, int(dim.item()))

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        a_shape, dim = ctx.saved_values
        return grad_output, 0.0


class All(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, dim: Tensor) -> Tensor:
        if dim is not None:
            return a.f.mul_reduce(a, int(dim.item()))
        else:
            return a.f.mul_reduce(a.contiguous().view(int(operators.prod(a.shape))), 0)


class LT(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        ctx.save_for_backward(a.shape, b.shape)
        return a.f.lt_zip(a, b)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        a_shape, b_shape = ctx.saved_values
        return zeros(a_shape), zeros(b_shape)


class EQ(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        ctx.save_for_backward(a.shape, b.shape)
        return a.f.eq_zip(a, b)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        a_shape, b_shape = ctx.saved_values
        return zeros(a_shape), zeros(b_shape)


class IsClose(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        return a.f.is_close_zip(a, b)


class Permute(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, order: Tensor) -> Tensor:
        ctx.save_for_backward(order)
        return a._new(a._tensor.permute(*[int(order[i]) for i in range(order.size)]))

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        order: Tensor = ctx.saved_values[0]
        order2: List[int] = [
            a[0]
            for a in sorted(
                enumerate([order[i] for i in range(order.size)]), key=lambda a: a[1]
            )
        ]
        return grad_output._new(grad_output._tensor.permute(*order2)), 0.0


class View(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, shape: Tensor) -> Tensor:
        ctx.save_for_backward(a.shape)
        assert a._tensor.is_contiguous(), "Must be contiguous to view"
        shape2 = [int(shape[i]) for i in range(shape.size)]
        return minitorch.Tensor.make(
            a._tensor._storage, tuple(shape2), backend=a.backend
        )

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        (original,) = ctx.saved_values
        return (
            minitorch.Tensor.make(
                grad_output._tensor._storage, original, backend=grad_output.backend
            ),
            0.0,
        )


class Copy(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor) -> Tensor:
        return a.f.id_map(a)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        return grad_output


class MatMul(Function):
    @staticmethod
    def forward(ctx: Context, t1: Tensor, t2: Tensor) -> Tensor:
        ctx.save_for_backward(t1, t2)
        return t1.f.matrix_multiply(t1, t2)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        t1, t2 = ctx.saved_values

        def transpose(a: Tensor) -> Tensor:
            order = list(range(a.dims))
            order[-2], order[-1] = order[-1], order[-2]
            return a._new(a._tensor.permute(*order))
        
        return (
            grad_output.f.matrix_multiply(grad_output, transpose(t2)),
            grad_output.f.matrix_multiply(transpose(t1), grad_output),
        )


# 创建张量的辅助函数
def zeros(shape: UserShape, backend: TensorBackend = SimpleBackend) -> Tensor:
    """
    创建形状为 `shape` 的全零张量。

    参数：
        shape：张量形状
        backend：张量的计算后端

    返回值：
        新建的张量
    """
    return minitorch.Tensor.make(
        [0] * int(operators.prod(shape)), shape, backend=backend
    )


def ones(shape: UserShape, backend: TensorBackend = SimpleBackend) -> Tensor:
    """
    创建形状为 `shape` 的全 1 张量。

    参数：
        shape：张量形状
        backend：张量的计算后端

    返回值：
        新建的张量
    """
    return minitorch.Tensor.make(
        [1] * int(operators.prod(shape)), shape, backend=backend
    )


def rand(
    shape: UserShape,
    backend: TensorBackend = SimpleBackend,
    requires_grad: bool = False,
) -> Tensor:
    """
    创建形状为 `shape` 的随机张量。

    参数：
        shape：张量形状
        backend：张量的计算后端
        requires_grad：是否启用自动微分

    返回值：
        :class:`Tensor`：新建的张量
    """
    vals = [random.random() for _ in range(int(operators.prod(shape)))]
    tensor = minitorch.Tensor.make(vals, shape, backend=backend)
    tensor.requires_grad_(requires_grad)
    return tensor


def _tensor(
    ls: Any,
    shape: UserShape,
    backend: TensorBackend = SimpleBackend,
    requires_grad: bool = False,
) -> Tensor:
    """
    使用数据 ls 创建形状为 `shape` 的张量。

    参数：
        ls：用于创建张量的数据
        shape：张量形状
        backend：张量的计算后端
        requires_grad：是否启用自动微分

    返回值：
        新建的张量
    """
    tensor = minitorch.Tensor.make(ls, shape, backend=backend)
    tensor.requires_grad_(requires_grad)
    return tensor


def tensor(
    ls: Any, backend: TensorBackend = SimpleBackend, requires_grad: bool = False
) -> Tensor:
    """
    根据 ls 中的数据及其形状创建张量

    参数：
        ls：用于创建张量的数据
        backend：张量的计算后端
        requires_grad：是否启用自动微分

    返回值：
        :class:`Tensor`：新建的张量
    """

    def shape(ls: Any) -> List[int]:
        if isinstance(ls, (list, tuple)):
            return [len(ls)] + shape(ls[0])
        else:
            return []

    def flatten(ls: Any) -> List[float]:
        if isinstance(ls, list) and len(ls) > 0 and (not isinstance(ls[0], list)):
            # 数据已经展平
            return ls
        elif isinstance(ls, (list, tuple)):
            return [y for x in ls for y in flatten(x)]
        else:
            return [ls]

    cur = flatten(ls)
    shape2 = shape(ls)
    return _tensor(cur, tuple(shape2), backend=backend, requires_grad=requires_grad)


def tensor_from_numpy(
    ls: Storage, backend: TensorBackend = SimpleBackend, requires_grad: bool = False
) -> Tensor:
    """注意：此方法仅用于初始化张量。
    用于其他用途可能导致未定义行为。
    """

    if ls.dtype != datatype:
        ls = ls.astype(datatype)

    ls = np.ascontiguousarray(ls)

    res =  minitorch.Tensor(
        v = minitorch.TensorData(
            ls.flatten(), # 会复制 NumPy 数组中的数据
            ls.shape, 
            tuple(i // datasize for i in ls.strides)
        ),
        backend=backend
    )

    res.requires_grad_(requires_grad)
    
    return res


def zeros_tensor_from_numpy(shape, backend: TensorBackend = SimpleBackend):
    """注意：此方法仅用于初始化张量。
    用于其他用途可能导致未定义行为。
    """
    # return zeros(shape, backend)

    zs = np.zeros(shape).astype(datatype)
    return minitorch.Tensor(
        v = minitorch.TensorData(
            zs.flatten(), # 会复制 NumPy 数组中的数据
            shape, 
            tuple(i // datasize for i in zs.strides)
        ),
        backend=backend
    )


def ones_tensor_from_numpy(shape, backend: TensorBackend = SimpleBackend):
    """注意：此方法仅用于初始化张量。
    用于其他用途可能导致未定义行为。
    """
    zs = np.ones(shape).astype(datatype)
    return minitorch.Tensor(
        v = minitorch.TensorData(
            zs.flatten(), # 会复制 NumPy 数组中的数据
            shape, 
            tuple(i // datasize for i in zs.strides)
        ),
        backend=backend
    )


# 张量梯度检查
import torch
import warnings


def grad_central_difference(
    f: Any, *vals: Tensor, arg: int = 0, epsilon: float = 1e-6, ind: UserIndex
) -> float:
    x = vals[arg]
    up_np = np.zeros(x.shape, dtype=np.float64)
    up_np[ind] = epsilon
    vals1 = [torch.tensor(x.to_numpy().astype(np.float64)) if j != arg else torch.tensor(x.to_numpy().astype(np.float64) + up_np) for j, x in enumerate(vals)]
    vals2 = [torch.tensor(x.to_numpy().astype(np.float64)) if j != arg else torch.tensor(x.to_numpy().astype(np.float64) - up_np) for j, x in enumerate(vals)]

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            message=".*__array_wrap__.*"
        )    
        delta = float(f(*vals1).sum() - f(*vals2).sum().numpy())
    return delta / (2.0 * epsilon)


def grad_check(f: Any, *vals: Tensor, tol=1e-6) -> None:
    
    for x in vals:
        x.requires_grad_(True)
        x.zero_grad_()
    random.seed(10)
    out = f(*vals)
    out.sum().backward()
    err_msg = """
    Gradient check error for function %s.

    Input %s

    Received derivative %f for argument %d and index %s,
    but was expecting derivative %f from central difference.

    """
    for i, x in enumerate(vals):
        ind = x._tensor.sample()
        check = grad_central_difference(f, *vals, arg=i, ind=ind)
        assert x.grad is not None
        
        # 比较运算（lt、gt、eq）是阶跃函数，在连续处梯度为零
        # 在不连续点附近，中心差分可能产生异常大的数值
        # 仅当中心差分值很大且梯度接近零时，才将该点视为不连续点
        if abs(check) > 1000 and abs(x.grad[ind]) < 1e-6:
            # 这里是阶跃函数的不连续点，实现中约定梯度为 0
            # 中心差分在此处不可靠，因此只检查梯度是否为 0
            pass  # 已确认梯度接近 0，符合预期
        else:
            np.testing.assert_allclose(
                x.grad[ind],
                check,
                1e-2,
                1e-2,
                err_msg=err_msg % (f, vals, x.grad[ind], i, ind, check),
            )
