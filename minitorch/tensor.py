"""
实现支持自动微分的核心 Tensor 对象。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import operators
from .autodiff import Context, Variable, backpropagate
from .tensor_data import TensorData
from .tensor_functions import (
    EQ,
    LT,
    Add,
    All,
    Copy,
    Exp,
    Inv,
    IsClose,
    Log,
    MatMul,
    Mul,
    Neg,
    Permute,
    ReLU,
    Sigmoid,
    Sum,
    View,
    tensor,
    tensor_from_numpy,
    zeros_tensor_from_numpy,
    PowerScalar,
    Tanh
)

if TYPE_CHECKING:
    from typing import Any, Iterable, List, Optional, Sequence, Tuple, Type, Union

    import numpy.typing as npt

    from .tensor_data import Shape, Storage, Strides, UserIndex, UserShape, UserStrides
    from .tensor_functions import Function
    from .tensor_ops import TensorBackend

    TensorLike = Union[float, int, "Tensor"]


datatype = np.float32

@dataclass
class History:
    """
    `History` 记录生成当前变量时
    所用的 `Function` 运算历史。
    """

    last_fn: Optional[Type[Function]] = None
    ctx: Optional[Context] = None
    inputs: Sequence[Tensor] = ()


_tensor_count = 0


class Tensor:
    """
    Tensor 将标量变量 Scalar 的概念推广到多维数组，
    是一种支持多维数据的 Variable。
    """

    backend: TensorBackend
    history: Optional[History]
    grad: Optional[Tensor]
    _tensor: TensorData
    unique_id: int
    name: str

    def __init__(
        self,
        v: TensorData,
        back: Optional[History] = None,
        name: Optional[str] = None,
        backend: Optional[TensorBackend] = None,
    ):
        global _tensor_count
        _tensor_count += 1
        self.unique_id = _tensor_count
        assert isinstance(v, TensorData)
        assert backend is not None
        self._tensor = v
        self.history = back
        self.backend = backend
        self.grad = None
        if name is not None:
            self.name = name
        else:
            self.name = str(self.unique_id)

        self.f = backend

    def requires_grad_(self, x: bool) -> None:
        if x:
            self.history = History()
        else:
            self.history = None

    def requires_grad(self) -> bool:
        return self.history is not None

    def to_numpy(self) -> npt.NDArray[datatype]:
        """
        返回值：
             转换为 NumPy 数组
        """
        return self.contiguous()._tensor._storage.reshape(self.shape)

    # 属性
    @property
    def shape(self) -> UserShape:
        """
        返回值：
             张量的形状
        """
        return self._tensor.shape

    @property
    def size(self) -> int:
        """
        返回值：
             int：张量的元素总数
        """
        return self._tensor.size

    @property
    def dims(self) -> int:
        """
        返回值：
             int：张量的维度数
        """
        return self._tensor.dims

    def _ensure_tensor(self, b: TensorLike) -> Tensor:
        "将 Python 数值转换为使用相同计算后端的张量。"
        if isinstance(b, (int, float)):
            c = Tensor.make([b], (1,), backend=self.backend)
        else:
            b._type_(self.backend)
            c = b
        return c

    # 运算方法
    def __add__(self, b: TensorLike) -> Tensor:
        return Add.apply(self, self._ensure_tensor(b))

    def __sub__(self, b: TensorLike) -> Tensor:
        return Add.apply(self, -self._ensure_tensor(b))

    def __mul__(self, b: TensorLike) -> Tensor:
        return Mul.apply(self, self._ensure_tensor(b))

    def __truediv__(self, b: TensorLike) -> Tensor:
        return Mul.apply(self, Inv.apply(self._ensure_tensor(b)))

    def __rtruediv__(self, b: TensorLike) -> Tensor:
        return Mul.apply(self._ensure_tensor(b), Inv.apply(self))

    def __matmul__(self, b: Tensor) -> Tensor:
        "从第 3 模块开始使用"
        return MatMul.apply(self, b)

    def __lt__(self, b: TensorLike) -> Tensor:
        return LT.apply(self, self._ensure_tensor(b))

    def __eq__(self, b: TensorLike) -> Tensor:  # type: ignore[override]
        return EQ.apply(self, self._ensure_tensor(b))

    def __gt__(self, b: TensorLike) -> Tensor:
        return LT.apply(self._ensure_tensor(b), self)

    def __neg__(self) -> Tensor:
        return Neg.apply(self)

    def __radd__(self, b: TensorLike) -> Tensor:
        return self + b

    def __rmul__(self, b: TensorLike) -> Tensor:
        return self * b
    
    def __pow__(self, b: TensorLike) -> Tensor: 
        if isinstance(b, (int, float)):
            return PowerScalar.apply(self, self._ensure_tensor(b))
        elif len(b.shape) == 1:
            return PowerScalar.apply(self, self._ensure_tensor(b))
        else:
            raise NotImplementedError

    def all(self, dim: Optional[int] = None) -> Tensor:
        if dim is None:
            return All.apply(self.view(self.size), self._ensure_tensor(0))
        else:
            return All.apply(self, self._ensure_tensor(dim))

    def is_close(self, y: Tensor) -> Tensor:
        return IsClose.apply(self, y)

    def sigmoid(self) -> Tensor:
        return Sigmoid.apply(self)

    def relu(self) -> Tensor:
        return ReLU.apply(self)

    def log(self) -> Tensor:
        return Log.apply(self)

    def exp(self) -> Tensor:
        return Exp.apply(self)
    
    def tanh(self) -> Tensor:
        return Tanh.apply(self)

    def item(self) -> float:
        assert self.size == 1
        x: float = self._tensor._storage[0]
        return x

    def sum(self, dim: Optional[int] = None) -> Tensor:
        "沿维度 `dim` 求和"
        if dim is None:
            return Sum.apply(self.contiguous().view(self.size), self._ensure_tensor(0))
        else:
            return Sum.apply(self, self._ensure_tensor(dim))

    def mean(self, dim: Optional[int] = None) -> Tensor:
        "沿维度 `dim` 求均值"
        if dim is not None:
            return self.sum(dim) / self.shape[dim]
        else:
            return self.sum() / self.size
    
    def var(self, dim: Optional[int] = None) -> Tensor:
        "沿维度 `dim` 求方差"
        if dim is not None:
            shape = self.shape
            
            mean = self.sum(dim) / self.shape[dim]
            # 当前形状已满足广播要求，无需再次调用 view
            mean = mean.contiguous()
            
            diff = self.__sub__(mean) ** 2
            diff = diff.sum(dim) / self.shape[dim]
            
            return diff
        else:
            shape = self.shape
            mean = self.sum() / self.size
            mean = mean.contiguous().view(shape)
            
            diff = self.__sub__(mean) ** 2
            diff = diff.sum() / self.size
            
            return diff

    def permute(self, *order: int) -> Tensor:
        "按照 *order 指定的顺序重排张量维度"
        return Permute.apply(self, tensor(list(order)))

    def view(self, *shape: int) -> Tensor:
        "在保持元素总数不变的情况下调整张量形状"
        return View.apply(self, tensor(list(shape)))

    def contiguous(self) -> Tensor:
        "返回数据相同、存储连续的张量"
        return Copy.apply(self)

    def __repr__(self) -> str:
        return self._tensor.to_string()

    def __getitem__(self, key: Union[int, UserIndex]) -> float:
        key2 = (key,) if isinstance(key, int) else key
        return self._tensor.get(key2)

    def __setitem__(self, key: Union[int, UserIndex], val: float) -> None:
        key2 = (key,) if isinstance(key, int) else key
        self._tensor.set(key2, val)

    # 自动微分使用的内部方法。
    def _type_(self, backend: TensorBackend) -> None:
        self.backend = backend
        if backend.cuda:  # pragma: no cover
            self._tensor.to_cuda_()

    def _new(self, tensor_data: TensorData) -> Tensor:
        return Tensor(tensor_data, backend=self.backend)

    @staticmethod
    def make(
        storage: Union[Storage, List[float]],
        shape: UserShape,
        strides: Optional[UserStrides] = None,
        backend: Optional[TensorBackend] = None,
    ) -> Tensor:
        "根据数据创建新张量"
        return Tensor(TensorData(storage, shape, strides), backend=backend)

    def expand(self, other: Tensor) -> Tensor:
        """
        处理涉及广播运算的反向传播。
        当 `backward` 输出的梯度与 `forward` 的输入
        形状不同时，调用此方法。


        参数：
            other：反向传播得到的梯度张量，必须能与 self 广播

        返回值：
            将 `other` 的梯度调整到与原输入匹配的形状后得到的张量

        """

        # 情况 1：两者形状相同。
        if self.shape == other.shape:
            return other

        # 情况 2：梯度张量比 self 小，通过广播扩展。
        true_shape = TensorData.shape_broadcast(self.shape, other.shape)
        buf = self.zeros(true_shape)
        self.backend.id_map(other, buf)
        if self.shape == true_shape:
            return buf

        # 情况 3：形状仍不一致，对多余的维度进行归约。
        out = buf
        orig_shape = [1] * (len(out.shape) - len(self.shape)) + list(self.shape)
        for dim, shape in enumerate(out.shape):
            if orig_shape[dim] == 1 and shape != 1:
                out = self.backend.add_reduce(out, dim)
        assert out.size == self.size, f"{out.shape} {self.shape}"
        # 以下为 2021 年修改的代码
        return Tensor.make(out._tensor._storage, self.shape, backend=self.backend)
        # END CODE CHANGE (2021)

    def zeros(self, shape: Optional[UserShape] = None) -> Tensor:
        def zero(shape: UserShape) -> Tensor:
            # return Tensor.make(
            #     [0.0] * int(operators.prod(shape)), shape, backend=self.backend
            # )
            return zeros_tensor_from_numpy(shape, self.backend)

        if shape is None:
            out = zero(self.shape)
        else:
            out = zero(shape)
        out._type_(self.backend)
        return out

    def tuple(self) -> Tuple[Storage, Shape, Strides]:
        return self._tensor.tuple()

    def detach(self) -> Tensor:
        return Tensor(self._tensor, backend=self.backend)

    # 反向传播所需的 Variable 接口

    def accumulate_derivative(self, x: Any) -> None:
        """
        将 `x` 累加到当前变量的梯度中。
        仅在自动微分过程中对叶节点调用此方法。

        参数：
            x：要累加的梯度值
        """
        assert self.is_leaf(), "Only leaf variables can have derivatives."
        if self.grad is None:
            self.grad = Tensor.make(
                [0] * int(operators.prod(self.shape)), self.shape, backend=self.backend
            )
        self.grad += x

    def is_leaf(self) -> bool:
        "如果变量由用户创建（没有 `last_fn`），则返回 True"
        return self.history is not None and self.history.last_fn is None

    def is_constant(self) -> bool:
        return self.history is None

    @property
    def parents(self) -> Iterable[Variable]:
        assert self.history is not None
        return self.history.inputs

    def chain_rule(self, d_output: Any) -> Iterable[Tuple[Variable, Any]]:
        h = self.history
        assert h is not None
        assert h.last_fn is not None
        assert h.ctx is not None

        x = h.last_fn._backward(h.ctx, d_output)
        assert len(x) == len(h.inputs), f"Bug in function {h.last_fn}"
        return [
            (inp, inp.expand(self._ensure_tensor(d_in)))
            for inp, d_in in zip(h.inputs, x)
        ]

    def backward(self, grad_output: Optional[Tensor] = None) -> None:
        if grad_output is None:
            assert self.shape == (1,), "Must provide grad_output if non-scalar"
            grad_output = Tensor.make([1.0], (1,), backend=self.backend)
        backpropagate(self, grad_output)

    def zero_grad_(self) -> None:  # pragma: no cover
        """
        重置当前变量的梯度。
        """
        self.grad = None