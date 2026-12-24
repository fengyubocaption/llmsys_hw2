from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Type

import numpy as np
from typing_extensions import Protocol

from . import operators
from .tensor_data import (
    MAX_DIMS,
    broadcast_index,
    index_to_position,
    shape_broadcast,
    to_index,
    IndexingError,
)

if TYPE_CHECKING:
    from .tensor import Tensor
    from .tensor_data import Index, Shape, Storage, Strides


class MapProto(Protocol):
    def __call__(self, x: Tensor, out: Optional[Tensor] = ..., /) -> Tensor:
        ...


class TensorOps:
    @staticmethod
    def map(fn: Callable[[float], float]) -> MapProto:
        pass

    @staticmethod
    def cmap(fn: Callable[[float], float]) -> Callable[[Tensor, Tensor], Tensor]:
        pass

    @staticmethod
    def zip(fn: Callable[[float, float], float]) -> Callable[[Tensor, Tensor], Tensor]:
        pass

    @staticmethod
    def reduce(
        fn: Callable[[float, float], float], start: float = 0.0
    ) -> Callable[[Tensor, int], Tensor]:
        pass

    @staticmethod
    def matrix_multiply(a: Tensor, b: Tensor) -> Tensor:
        raise NotImplementedError("Not implemented in this assignment")

    cuda = False


class TensorBackend:
    def __init__(self, ops: Type[TensorOps]):
        """
        根据传入的 `tensor_ops` 对象动态构建张量计算后端。
        该对象需实现 map、zip 和 reduce 三个高阶函数。

        参数：
            ops：张量运算对象，参见 `tensor_ops.py`


        返回值：
            一组张量运算函数

        """

        # 一元映射运算
        self.neg_map = ops.map(operators.neg)
        self.sigmoid_map = ops.map(operators.sigmoid)
        self.relu_map = ops.map(operators.relu)
        self.log_map = ops.map(operators.log)
        self.exp_map = ops.map(operators.exp)
        self.id_map = ops.map(operators.id)
        self.id_cmap = ops.cmap(operators.id)
        self.inv_map = ops.map(operators.inv)
        self.tanh_map = ops.map(operators.tanh)

        # 二元逐元素运算
        self.add_zip = ops.zip(operators.add)
        self.mul_zip = ops.zip(operators.mul)
        self.lt_zip = ops.zip(operators.lt)
        self.eq_zip = ops.zip(operators.eq)
        self.is_close_zip = ops.zip(operators.is_close)
        self.relu_back_zip = ops.zip(operators.relu_back)
        self.log_back_zip = ops.zip(operators.log_back)
        self.inv_back_zip = ops.zip(operators.inv_back)
        self.pow_scalar_zip = ops.zip(operators.pow)

        # 归约运算
        self.add_reduce = ops.reduce(operators.add, 0.0)
        self.mul_reduce = ops.reduce(operators.mul, 1.0)
        self.matrix_multiply = ops.matrix_multiply
        self.cuda = ops.cuda


class SimpleOps(TensorOps):
    @staticmethod
    def map(fn: Callable[[float], float]) -> MapProto:
        """
        张量映射高阶函数 map::

          fn_map = map(fn)
          fn_map(a, out)
          out

        普通版本::

            for i:
                for j:
                    out[i, j] = fn(a[i, j])

        广播版本（`a` 的形状可能小于 `out`）::

            for i:
                for j:
                    out[i, j] = fn(a[i, 0])

        参数：
            fn：接收一个浮点数并返回一个浮点数的函数。
            a (:class:`TensorData`)：待映射的张量
            out (:class:`TensorData`)：可选，用于写入结果的张量，
                   其形状应与 `a` 的广播规则兼容

        返回值：
            新生成的张量数据
        """

        f = tensor_map(fn)

        def ret(a: Tensor, out: Optional[Tensor] = None) -> Tensor:
            if out is None:
                out = a.zeros(a.shape)
            f(*out.tuple(), *a.tuple())
            return out

        return ret

    @staticmethod
    def zip(
        fn: Callable[[float, float], float]
    ) -> Callable[["Tensor", "Tensor"], "Tensor"]:
        """
        张量逐元素配对运算的高阶函数 zip::

          fn_zip = zip(fn)
          out = fn_zip(a, b)

        普通版本::

            for i:
                for j:
                    out[i, j] = fn(a[i, j], b[i, j])

        广播版本（`a` 和 `b` 的形状都可能小于 `out`）::

            for i:
                for j:
                    out[i, j] = fn(a[i, 0], b[0, j])


        参数：
            fn：接收两个浮点数并返回一个浮点数的函数
            a (:class:`TensorData`)：第一个输入张量
            b (:class:`TensorData`)：第二个输入张量

        返回值：
            :class:`TensorData`：新生成的张量数据
        """

        f = tensor_zip(fn)

        def ret(a: "Tensor", b: "Tensor") -> "Tensor":
            if a.shape != b.shape:
                c_shape = shape_broadcast(a.shape, b.shape)
            else:
                c_shape = a.shape
            out = a.zeros(c_shape)
            f(*out.tuple(), *a.tuple(), *b.tuple())
            return out

        return ret

    @staticmethod
    def reduce(
        fn: Callable[[float, float], float], start: float = 0.0
    ) -> Callable[["Tensor", int], "Tensor"]:
        """
        张量归约高阶函数 reduce::

          fn_reduce = reduce(fn)
          out = fn_reduce(a, dim)

        普通版本::

            for j:
                out[1, j] = start
                for i:
                    out[1, j] = fn(out[1, j], a[i, j])


        参数：
            fn：接收两个浮点数并返回一个浮点数的函数
            a (:class:`TensorData`)：待归约的张量
            dim (int)：执行归约的维度编号

        返回值：
            :class:`TensorData`：新生成的张量
        """
        f = tensor_reduce(fn)

        def ret(a: "Tensor", dim: int) -> "Tensor":
            out_shape = list(a.shape)
            out_shape[dim] = 1

            # 求和以外的归约运算可能需要其他初始值。
            out = a.zeros(tuple(out_shape))
            out._tensor._storage[:] = start

            f(*out.tuple(), *a.tuple(), dim)
            return out

        return ret

    @staticmethod
    def matrix_multiply(a: "Tensor", b: "Tensor") -> "Tensor":
        """
        对两个张量执行矩阵乘法。
        
        参数：
            a：第一个张量，形状为 (..., m, n)
            b：第二个张量，形状为 (..., n, p)
            
        返回值：
            形状为 (..., m, p) 的张量
        """
        # 获取输入张量的形状
        a_shape = a.shape
        b_shape = b.shape
        
        # 检查能否执行矩阵乘法
        if len(a_shape) < 2 or len(b_shape) < 2:
            raise ValueError("Both tensors must be at least 2D for matrix multiplication")
        
        # 最后两个维度表示矩阵，左矩阵的列数必须等于右矩阵的行数
        # a：(..., m, n)，b：(..., n, p)，结果：(..., m, p)
        m, n = a_shape[-2], a_shape[-1]
        n2, p = b_shape[-2], b_shape[-1]
        
        if n != n2:
            raise ValueError(f"Matrix multiplication requires compatible dimensions: {a_shape} and {b_shape}")
        
        # 处理高维张量的广播
        # 对前面的批次维度进行广播
        if len(a_shape) > 2 or len(b_shape) > 2:
            # 获取批次维度（不含最后两个维度）
            a_leading = a_shape[:-2]
            b_leading = b_shape[:-2]
            
            # 对前面的批次维度进行广播
            try:
                leading_shape = shape_broadcast(a_leading, b_leading)
            except IndexingError:
                raise ValueError(f"Cannot broadcast leading dimensions: {a_leading} and {b_leading}")
            
            # 确定输出形状
            out_shape = leading_shape + (m, p)
        else:
            out_shape = (m, p)
        
        # 创建输出张量
        out = a.zeros(out_shape)
        
        # 获取张量的底层数据
        a_storage, a_shape_array, a_strides = a.tuple()
        b_storage, b_shape_array, b_strides = b.tuple()
        out_storage, out_shape_array, out_strides = out.tuple()
        
        # 执行矩阵乘法
        # 对每个输出位置 (i, j)，沿 k 维度求和
        for i in range(m):
            for j in range(p):
                # 计算 C[i,j] = sum(A[i,k] * B[k,j] for k in range(n))
                sum_val = 0.0
                for k in range(n):
                    # 读取 A[i,k]
                    a_index = np.array([i, k])
                    a_pos = index_to_position(a_index, a_strides)
                    a_val = a_storage[a_pos]
                    
                    # 读取 B[k,j]
                    b_index = np.array([k, j])
                    b_pos = index_to_position(b_index, b_strides)
                    b_val = b_storage[b_pos]
                    
                    # 累加乘积
                    sum_val += a_val * b_val
                
                # 写入结果
                out_index = np.array([i, j])
                out_pos = index_to_position(out_index, out_strides)
                out_storage[out_pos] = sum_val
        
        return out

    is_cuda = False


# 底层实现


def tensor_map(
    fn: Callable[[float], float]
) -> Callable[[Storage, Shape, Strides, Storage, Shape, Strides], None]:
    """
    张量映射运算 map 的底层实现，
    支持步长不同的张量。

    普通版本：

    * 逐元素应用 `fn` 并将结果写入 `out`。
      输入值来自 `in_storage`，这里假设 `out_shape` 与 `in_shape`
      相同。

    广播版本：

    * 逐元素应用 `fn` 并将结果写入 `out`。
      输入值来自 `in_storage`，这里假设 `out_shape` 与 `in_shape`
      满足广播规则，且 `in_shape` 小于 `out_shape`。

    参数：
        fn：接收一个浮点数并返回一个浮点数的函数

    返回值：
        张量映射函数。
    """

    def _map(
        out: Storage,
        out_shape: Shape,
        out_strides: Strides,
        in_storage: Storage,
        in_shape: Shape,
        in_strides: Strides,
    ) -> None:
        out_index: Index = np.zeros(MAX_DIMS, np.int16)
        in_index: Index = np.zeros(MAX_DIMS, np.int16)
        for i in range(len(out)):
            to_index(i, out_shape, out_index)
            broadcast_index(out_index, out_shape, in_shape, in_index)
            o = index_to_position(out_index, out_strides)
            j = index_to_position(in_index, in_strides)
            out[o] = fn(in_storage[j])

    return _map


def tensor_zip(
    fn: Callable[[float, float], float]
) -> Callable[
    [Storage, Shape, Strides, Storage, Shape, Strides, Storage, Shape, Strides], None
]:
    """
    张量逐元素配对运算 zip 的底层实现，
    支持步长不同的张量。

    普通版本：

    * 逐元素应用 `fn` 并将结果写入 `out`。
      输入值来自 `a_storage` 和 `b_storage`，这里假设 `out_shape`
      与 `a_shape` 相同。

    广播版本：

    * 逐元素应用 `fn` 并将结果写入 `out`。
      输入值来自 `a_storage` 和 `b_storage`，这里假设 `a_shape`
      和 `b_shape` 可广播到 `out_shape`。

    参数：
        fn：接收两个浮点数并返回一个浮点数的函数

    返回值：
        张量逐元素配对运算函数。
    """

    def _zip(
        out: Storage,
        out_shape: Shape,
        out_strides: Strides,
        a_storage: Storage,
        a_shape: Shape,
        a_strides: Strides,
        b_storage: Storage,
        b_shape: Shape,
        b_strides: Strides,
    ) -> None:
        out_index: Index = np.zeros(MAX_DIMS, np.int32)
        a_index: Index = np.zeros(MAX_DIMS, np.int32)
        b_index: Index = np.zeros(MAX_DIMS, np.int32)
        for i in range(len(out)):
            to_index(i, out_shape, out_index)
            o = index_to_position(out_index, out_strides)
            broadcast_index(out_index, out_shape, a_shape, a_index)
            j = index_to_position(a_index, a_strides)
            broadcast_index(out_index, out_shape, b_shape, b_index)
            k = index_to_position(b_index, b_strides)
            out[o] = fn(a_storage[j], b_storage[k])

    return _zip


def tensor_reduce(
    fn: Callable[[float, float], float]
) -> Callable[[Storage, Shape, Strides, Storage, Shape, Strides, int], None]:
    """
    张量归约运算 reduce 的底层实现。

    * `out_shape` 与 `a_shape` 仅在归约维度上不同，
       输出在 `reduce_dim` 维度上的长度为 `1`。

    参数：
        fn：接收两个浮点数并返回一个浮点数的归约函数

    返回值：
        张量归约函数。
    """

    def _reduce(
        out: Storage,
        out_shape: Shape,
        out_strides: Strides,
        a_storage: Storage,
        a_shape: Shape,
        a_strides: Strides,
        reduce_dim: int,
    ) -> None:
        out_index: Index = np.zeros(MAX_DIMS, np.int32)
        reduce_size = a_shape[reduce_dim]
        for i in range(len(out)):
            to_index(i, out_shape, out_index)
            o = index_to_position(out_index, out_strides)
            for s in range(reduce_size):
                out_index[reduce_dim] = s
                j = index_to_position(out_index, a_strides)
                out[o] = fn(out[o], a_storage[j])

    return _reduce


SimpleBackend = TensorBackend(SimpleOps)