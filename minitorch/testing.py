# type: ignore

from typing import Callable, Generic, Iterable, Tuple, TypeVar

import minitorch.operators as operators

A = TypeVar("A")


class MathTest(Generic[A]):
    @staticmethod
    def neg(a: A) -> A:
        "对输入取相反数"
        return -a

    @staticmethod
    def addConstant(a: A) -> A:
        "将输入加上一个常数"
        return 5 + a

    @staticmethod
    def square(a: A) -> A:
        "用乘法计算平方"
        return a * a

    @staticmethod
    def cube(a: A) -> A:
        "用乘法计算立方"
        return a * a * a

    @staticmethod
    def subConstant(a: A) -> A:
        "从输入中减去一个常数"
        return a - 5

    @staticmethod
    def multConstant(a: A) -> A:
        "将输入乘以一个常数"
        return 5 * a

    @staticmethod
    def div(a: A) -> A:
        "将输入除以一个常数"
        return a / 5

    @staticmethod
    def inv(a: A) -> A:
        "先相加再取倒数"
        return operators.inv(a + 3.5)

    @staticmethod
    def sig(a: A) -> A:
        "应用 sigmoid 函数"
        return operators.sigmoid(a)

    @staticmethod
    def log(a: A) -> A:
        "对较大的值取对数"
        return operators.log(a + 100000)

    @staticmethod
    def relu(a: A) -> A:
        "应用 ReLU 函数"
        return operators.relu(a + 5.5)

    @staticmethod
    def exp(a: A) -> A:
        "对较小的值计算指数函数"
        return operators.exp(a - 200)

    @staticmethod
    def explog(a: A) -> A:
        return operators.log(a + 100000) + operators.exp(a - 200)

    @staticmethod
    def add2(a: A, b: A) -> A:
        "将两个输入相加"
        return a + b

    @staticmethod
    def mul2(a: A, b: A) -> A:
        "将两个输入相乘"
        return a * b

    @staticmethod
    def div2(a: A, b: A) -> A:
        "将两个输入相除"
        return a / (b + 5.5)

    @staticmethod
    def gt2(a: A, b: A) -> A:
        return operators.lt(b, a + 1.2)

    @staticmethod
    def lt2(a: A, b: A) -> A:
        return operators.lt(a + 1.2, b)

    @staticmethod
    def eq2(a: A, b: A) -> A:
        return operators.eq(a, (b + 5.5))

    @staticmethod
    def sum_red(a: Iterable[A]) -> A:
        return operators.sum(a)

    @staticmethod
    def mean_red(a: Iterable[A]) -> A:
        return operators.sum(a) / float(len(a))

    @staticmethod
    def mean_full_red(a: Iterable[A]) -> A:
        return operators.sum(a) / float(len(a))

    @staticmethod
    def complex(a: A) -> A:
        return (
            operators.log(
                operators.sigmoid(
                    operators.relu(operators.relu(a * 10 + 7) * 6 + 5) * 10
                )
            )
            / 50
        )

    @classmethod
    def _tests(
        cls,
    ) -> Tuple[
        Tuple[str, Callable[[A], A]],
        Tuple[str, Callable[[A, A], A]],
        Tuple[str, Callable[[Iterable[A]], A]],
    ]:
        """
        返回所有数学运算测试的列表。
        """
        one_arg = []
        two_arg = []
        red_arg = []
        for k in dir(MathTest):
            if callable(getattr(MathTest, k)) and not k.startswith("_"):
                base_fn = getattr(cls, k)
                # scalar_fn = getattr(cls, k)
                tup = (k, base_fn)
                if k.endswith("2"):
                    two_arg.append(tup)
                elif k.endswith("red"):
                    red_arg.append(tup)
                else:
                    one_arg.append(tup)
        return one_arg, two_arg, red_arg

    @classmethod
    def _comp_testing(cls):
        one_arg, two_arg, red_arg = cls._tests()
        one_argv, two_argv, red_argv = MathTest._tests()
        one_arg = [(n1, f2, f1) for (n1, f1), (n2, f2) in zip(one_arg, one_argv)]
        two_arg = [(n1, f2, f1) for (n1, f1), (n2, f2) in zip(two_arg, two_argv)]
        red_arg = [(n1, f2, f1) for (n1, f1), (n2, f2) in zip(red_arg, red_argv)]
        return one_arg, two_arg, red_arg


class MathTestVariable(MathTest):
    @staticmethod
    def inv(a):
        return 1.0 / (a + 3.5)

    @staticmethod
    def sig(x):
        return x.sigmoid()

    @staticmethod
    def log(x):
        return (x + 100000).log()

    @staticmethod
    def relu(x):
        return (x + 5.5).relu()

    @staticmethod
    def exp(a):
        return (a - 200).exp()

    @staticmethod
    def explog(a):
        return (a + 100000).log() + (a - 200).exp()

    @staticmethod
    def sum_red(a):
        return a.sum(0)

    @staticmethod
    def mean_red(a):
        return a.mean(0)

    @staticmethod
    def mean_full_red(a):
        return a.mean()

    @staticmethod
    def eq2(a, b):
        return a == (b + 5.5)

    @staticmethod
    def gt2(a, b):
        return a + 1.2 > b

    @staticmethod
    def lt2(a, b):
        return a + 1.2 < b

    @staticmethod
    def complex(a):
        return (((a * 10 + 7).relu() * 6 + 5).relu() * 10).sigmoid().log() / 50


# one_arg, two_arg, red_arg = MathTestVariable._comp_testing()
# for i, (name, f1, f2) in enumerate(two_arg):
#     print(f"ONE_ARG{i+1} = {name}")