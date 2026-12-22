from dataclasses import dataclass
from typing import Any, Iterable, List, Tuple

from typing_extensions import Protocol


def central_difference(f: Any, *vals: Any, arg: int = 0, epsilon: float = 1e-6) -> Any:
    r"""
    用中心差分法近似计算函数 `f` 对指定参数的偏导数。

    详见 :doc:`derivative` 或 https://en.wikipedia.org/wiki/Finite_difference 。

    参数：
        f：接收 n 个标量参数并返回一个值的任意函数
        *vals：n 个浮点数 $x_0 \ldots x_{n-1}$
        arg：要求偏导数的参数下标 $i$
        epsilon：一个很小的常数，作为差分步长

    返回值：
        偏导数 $f'_i(x_0, \ldots, x_{n-1})$ 的近似值
    """
    vals1 = [v for v in vals]
    vals2 = [v for v in vals]
    vals1[arg] = vals1[arg] + epsilon
    vals2[arg] = vals2[arg] - epsilon
    delta = f(*vals1) - f(*vals2)
    return delta / (2 * epsilon)


variable_count = 1


class Variable(Protocol):
    def accumulate_derivative(self, x: Any) -> None:
        """
        累加当前变量的导数（梯度）。

        参数：
            x (Any)：要累加的梯度值。
        """
        pass

    @property
    def unique_id(self) -> int:
        """
        返回值：
            int：当前变量的唯一标识符。
        """
        pass

    def is_leaf(self) -> bool:
        """
        判断当前变量是否为计算图中的叶节点。

        返回值：
            bool：若为叶节点，返回 True，否则返回 False。
        """
        pass

    def is_constant(self) -> bool:
        """
        判断当前变量是否表示常量。

        返回值：
            bool：若为常量，返回 True，否则返回 False。
        """
        pass

    @property
    def parents(self) -> Iterable["Variable"]:
        """
        返回当前变量在计算图中的父节点。

        返回值：
            Iterable[Variable]：由当前变量的父节点组成的可迭代对象。
        """
        pass

    def chain_rule(self, d_output: Any) -> Iterable[Tuple["Variable", Any]]:
        """
        使用链式法则计算当前变量对各父节点的梯度贡献。

        参数：
            d_output (Any)：输出对当前变量的梯度。

        返回值：
            Iterable[Tuple[Variable, Any]]：一个可迭代对象，其中每个元组
                包含一个父节点及其对应的梯度贡献。
        """
        pass


def topological_sort(variable: Variable) -> Iterable[Variable]:
    """
    对计算图中的节点进行拓扑排序。

    参数：
        variable：计算图最右端的变量（输出节点）

    返回值：
        从最右端开始，按拓扑顺序排列的所有非常量变量。
    
    提示：
        1. 使用深度优先搜索，以后序方式遍历计算图。
        2. 访问完当前节点的所有子节点后，
            将当前节点插入结果列表的开头。
    """
    # BEGIN HW2_1
    visited = set()
    order: List[Variable] = []

    def visit(node: Variable) -> None:
        if node.unique_id in visited or node.is_constant():
            return
        visited.add(node.unique_id)

        if not node.is_leaf():
            for parent in node.parents:
                visit(parent)
        order.append(node)

    visit(variable)
    # 反转后序遍历结果，让每个节点排在它的所有输入之前。
    order.reverse()
    return order
    # END HW2_1


def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    在计算图上执行反向传播，
    计算各叶节点的导数。

    参数：
        variable：计算图最右端的变量（输出节点）
        deriv：从该变量向叶节点反向传播的初始导数。

    无返回值。应通过 `accumulate_derivative` 将结果累加到各叶节点的导数中。

    提示：
        1. 按拓扑顺序遍历节点。
        2. 如果当前节点是叶节点，则累加其导数。
        3. 否则，使用链式法则反向传播导数。
    """
    # BEGIN HW2_1
    # 用节点的唯一标识符记录本次反向传播中收到的梯度之和。
    gradients = {variable.unique_id: deriv}

    for node in topological_sort(variable):
        grad = gradients[node.unique_id]
        if node.is_leaf():
            node.accumulate_derivative(grad)
            continue

        for parent, contribution in node.chain_rule(grad):
            if parent.is_constant():
                continue

            # 同一个父节点可能通过多条路径收到梯度。
            parent_id = parent.unique_id
            if parent_id in gradients:
                gradients[parent_id] = gradients[parent_id] + contribution
            else:
                gradients[parent_id] = contribution
    # END HW2_1


@dataclass
class Context:
    """
    `Function` 使用 `Context` 类保存前向传播过程中的信息。
    """

    no_grad: bool = False
    saved_values: Tuple[Any, ...] = ()

    def save_for_backward(self, *values: Any) -> None:
        "如果反向传播需要用到给定的 `values`，则将其保存。"
        if self.no_grad:
            return
        self.saved_values = values

    @property
    def saved_tensors(self) -> Tuple[Any, ...]:
        return self.saved_values
