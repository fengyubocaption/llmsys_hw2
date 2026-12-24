from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple


class Module:
    """
    每个模块都可以保存参数和子模块。模块之间形成树形结构，
    是构建多层神经网络的基础。

    属性：
        _modules：保存直接子模块
        _parameters：保存当前模块的参数
        training：标记模块处于训练模式还是评估模式

    """

    _modules: Dict[str, Module]
    _parameters: Dict[str, Parameter]
    training: bool

    def __init__(self) -> None:
        self._modules = {}
        self._parameters = {}
        self.training = True

    def modules(self) -> Sequence[Module]:
        "返回当前模块的直接子模块。"
        m: Dict[str, Module] = self.__dict__["_modules"]
        return list(m.values())

    def train(self) -> None:
        "将当前模块及其所有下级模块切换到训练模式。"
        # ASSIGN0.4
        for m in self.modules():
            m.train()
        self.training = True
        # END ASSIGN0.4

    def eval(self) -> None:
        "将当前模块及其所有下级模块切换到评估模式。"
        for m in self.modules():
            m.eval()
        self.training = False

    def named_parameters(self) -> Sequence[Tuple[str, Parameter]]:
        """
        收集当前模块及其所有下级模块的参数。


        返回值：
            每个参数的名称及其对应的 `Parameter` 对象。
        """

        # 收集当前模块的参数并为其命名。
        parameters = {}
        for k, v in self._parameters.items():
            parameters[k] = v

        # 递归遍历子模块
        for mod_name, m in self._modules.items():
            for k, v in m.named_parameters():
                parameters[f"{mod_name}.{k}"] = v
        return list(parameters.items())

    def parameters(self) -> Sequence[Parameter]:
        "枚举当前模块及其所有下级模块的参数。"
        return [j for _, j in self.named_parameters()]

    def add_parameter(self, k: str, v: Any) -> Parameter:
        """
        手动添加参数，尤其适合添加标量参数。

        参数：
            k：参数在当前模块中的名称。
            v：参数值。

        返回值：
            新建的参数。
        """
        val = Parameter(v, k)
        self.__dict__["_parameters"][k] = val
        return val

    def __setattr__(self, key: str, val: Parameter) -> None:
        if isinstance(val, Parameter):
            self.__dict__["_parameters"][key] = val
        elif isinstance(val, Module):
            self.__dict__["_modules"][key] = val
        else:
            super().__setattr__(key, val)

    def __getattr__(self, key: str) -> Any:
        if key in self.__dict__["_parameters"]:
            return self.__dict__["_parameters"][key]

        if key in self.__dict__["_modules"]:
            return self.__dict__["_modules"][key]
        return None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def __repr__(self) -> str:
        def _addindent(s_: str, numSpaces: int) -> str:
            s2 = s_.split("\n")
            if len(s2) == 1:
                return s_
            first = s2.pop(0)
            s2 = [(numSpaces * " ") + line for line in s2]
            s = "\n".join(s2)
            s = first + "\n" + s
            return s

        child_lines = []

        for key, module in self._modules.items():
            mod_str = repr(module)
            mod_str = _addindent(mod_str, 2)
            child_lines.append("(" + key + "): " + mod_str)
        lines = child_lines

        main_str = self.__class__.__name__ + "("
        if lines:
            # 大多数内置模块使用这种简洁的单行描述
            main_str += "\n  " + "\n  ".join(lines) + "\n"

        main_str += ")"
        return main_str


class Parameter:
    """
    `Parameter` 是保存在 `Module` 中的特殊容器。

    它通常用于保存 `Variable`，
    为方便测试，也允许保存任意类型的值。
    """

    def __init__(self, x: Any, name: Optional[str] = None) -> None:
        self.value = x
        self.name = name
        if hasattr(x, "requires_grad_"):
            self.value.requires_grad_(True)
            if self.name:
                self.value.name = self.name

    def update(self, x: Any) -> None:
        "更新参数值。"
        self.value = x
        if hasattr(x, "requires_grad_"):
            self.value.requires_grad_(True)
            if self.name:
                self.value.name = self.name

    def __repr__(self) -> str:
        return repr(self.value)

    def __str__(self) -> str:
        return str(self.value)
