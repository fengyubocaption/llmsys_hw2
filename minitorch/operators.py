"""
整个项目共用的核心数学运算。
"""

import math
from typing import Callable, Iterable


def pow(x: float, y: float) -> float: 
    return x ** y


def tanh(x: float) -> float: 
    return math.tanh(x)


def mul(x: float, y: float) -> float:
    "$f(x, y) = x * y$"
    return x * y


def id(x: float) -> float:
    "$f(x) = x$"
    return x


def add(x: float, y: float) -> float:
    "$f(x, y) = x + y$"
    return x + y


def neg(x: float) -> float:
    "$f(x) = -x$"
    return -x


def lt(x: float, y: float) -> float:
    "若 x 小于 y，则 $f(x, y) = 1.0$，否则为 0.0"
    return 1.0 if x < y else 0.0


def eq(x: float, y: float) -> float:
    "若 x 等于 y，则 $f(x, y) = 1.0$，否则为 0.0"
    return 1.0 if x == y else 0.0


def max(x: float, y: float) -> float:
    "若 x 大于 y，则 $f(x, y) = x$，否则为 y"
    return x if x > y else y


def is_close(x: float, y: float) -> float:
    "$f(x) = |x - y| < 1e-2$"
    return (x - y < 1e-2) and (y - x < 1e-2)


def sigmoid(x: float) -> float:
    r"""
    $f(x) =  \frac{1.0}{(1.0 + e^{-x})}$

    （参见 https://en.wikipedia.org/wiki/Sigmoid_function ）

    为提高数值稳定性，按以下方式分段计算：

    当 x >= 0 时，$f(x) = 1/(1 + e^{-x})$，

    否则 $f(x) = e^x/(1 + e^x)$。
    """
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    else:
        return math.exp(x) / (1.0 + math.exp(x))


def relu(x: float) -> float:
    """
    若 x 大于 0，则 $f(x) = x$，否则为 0

    （参见 https://en.wikipedia.org/wiki/Rectifier_(neural_networks) ）
    """
    return x if x > 0 else 0.0


EPS = 1e-6


def log(x: float) -> float:
    "$f(x) = log(x)$"
    return math.log(x + EPS)


def exp(x: float) -> float:
    "$f(x) = e^{x}$"
    return math.exp(x)


def log_back(x: float, d: float) -> float:
    r"当 $f = log$ 时，计算 $d \times f'(x)$"
    return d / (x + EPS)


def inv(x: float) -> float:
    "$f(x) = 1/x$"
    return 1.0 / x


def inv_back(x: float, d: float) -> float:
    r"当 $f(x) = 1/x$ 时，计算 $d \times f'(x)$"
    return -(1.0 / x**2) * d


def relu_back(x: float, d: float) -> float:
    r"当 $f = relu$ 时，计算 $d \times f'(x)$"
    return d if x > 0 else 0.0


# ## 任务 0.3

# 用于练习的基础高阶函数库。


def map(fn: Callable[[float], float]) -> Callable[[Iterable[float]], Iterable[float]]:
    """
    高阶函数 map（映射）。

    参见 https://en.wikipedia.org/wiki/Map_(higher-order_function)

    参数：
        fn：接收一个值并返回一个值的函数。

    返回值：
         返回一个接收列表的函数，它对每个元素应用 `fn`，
         并将结果组成新列表返回。
    """
    def _map(ls: Iterable[float]) -> Iterable[float]:
        ret = []
        for x in ls:
            ret.append(fn(x))
        return ret

    return _map


def negList(ls: Iterable[float]) -> Iterable[float]:
    "使用 `map` 和 `neg` 对 `ls` 中的每个元素取相反数。"
    return map(neg)(ls)


def zipWith(
    fn: Callable[[float, float], float]
) -> Callable[[Iterable[float], Iterable[float]], Iterable[float]]:
    """
    高阶函数 zipWith（也称 map2）。

    参见 https://en.wikipedia.org/wiki/Map_(higher-order_function)

    参数：
        fn：将两个值合并成一个值的函数

    返回值：
         返回一个接收两个等长列表 `ls1` 和 `ls2` 的函数，
         它对每对对应元素应用 fn(x, y)，并将结果组成新列表返回。

    """
    def _zipWith(ls1: Iterable[float], ls2: Iterable[float]) -> Iterable[float]:
        ret = []
        for x, y in zip(ls1, ls2):
            ret.append(fn(x, y))
        return ret

    return _zipWith


def addLists(ls1: Iterable[float], ls2: Iterable[float]) -> Iterable[float]:
    "使用 `zipWith` 和 `add` 将 `ls1` 和 `ls2` 的对应元素相加。"
    return zipWith(add)(ls1, ls2)


def reduce(
    fn: Callable[[float, float], float], start: float
) -> Callable[[Iterable[float]], float]:
    r"""
    高阶函数 reduce（归约）。

    参数：
        fn：将两个值合并成一个值的函数
        start：初始值 $x_0$

    返回值：
         返回一个接收列表 `ls` 的函数。列表中的元素为
         $x_1 \ldots x_n$，归约计算方式为 :math:`fn(x_3, fn(x_2,
         fn(x_1, x_0)))`
    """
    def _reduce(ls: Iterable[float]) -> float:
        val = start
        for l in ls:
            val = fn(val, l)
        return val

    return _reduce


def sum(ls: Iterable[float]) -> float:
    "使用 `reduce` 和 `add` 计算列表中所有元素的和。"
    return reduce(add, 0.0)(ls)


def prod(ls: Iterable[float]) -> float:
    "使用 `reduce` 和 `mul` 计算列表中所有元素的乘积。"
    return reduce(mul, 1.0)(ls)
