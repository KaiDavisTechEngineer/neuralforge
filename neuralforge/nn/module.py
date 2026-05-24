"""Base ``Module`` class — every layer inherits from this.

The Module pattern (introduced by Torch and adopted by PyTorch) provides:
  - Recursive parameter collection via ``.parameters()``
  - Automatic submodule registration via attribute assignment
  - A ``train()`` / ``eval()`` switch so layers like Dropout and BatchNorm
    can behave differently at training vs. inference time
"""
from __future__ import annotations

from typing import Iterator, List, OrderedDict
from collections import OrderedDict as ODict

from neuralforge.tensor import Tensor


class Parameter(Tensor):
    """A Tensor that is automatically registered as a learnable parameter.

    Concretely: any attribute on a Module that is a Parameter shows up in
    ``module.parameters()`` and gets gradients during ``backward()``.
    """

    def __init__(self, data, requires_grad: bool = True) -> None:
        super().__init__(data, requires_grad=requires_grad)


class Module:
    """Base class for neural network components.

    Subclasses override ``forward()``. Submodules and parameters assigned as
    attributes are auto-registered and discovered recursively.
    """

    def __init__(self) -> None:
        self._parameters: "ODict[str, Parameter]" = ODict()
        self._modules: "ODict[str, Module]" = ODict()
        self.training: bool = True

    # ------------------------------------------------------ attribute hooks
    def __setattr__(self, name: str, value) -> None:
        # Ensure registries exist (subclass __init__ may run before super().__init__).
        if "_parameters" not in self.__dict__:
            object.__setattr__(self, "_parameters", ODict())
        if "_modules" not in self.__dict__:
            object.__setattr__(self, "_modules", ODict())

        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    # ------------------------------------------------------ forward API
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__}.forward() must be overridden by subclasses."
        )

    # ------------------------------------------------------ recursive collectors
    def parameters(self) -> Iterator[Parameter]:
        """Yield every learnable parameter in this module and its submodules."""
        for p in self._parameters.values():
            yield p
        for m in self._modules.values():
            yield from m.parameters()

    def named_parameters(self, prefix: str = "") -> Iterator:
        for name, p in self._parameters.items():
            yield (f"{prefix}{name}" if not prefix else f"{prefix}.{name}", p)
        for mod_name, m in self._modules.items():
            sub_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
            yield from m.named_parameters(sub_prefix)

    def modules(self) -> Iterator["Module"]:
        yield self
        for m in self._modules.values():
            yield from m.modules()

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    # ------------------------------------------------------ mode switching
    def train(self, mode: bool = True) -> "Module":
        self.training = mode
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def num_parameters(self) -> int:
        return sum(p.size for p in self.parameters())

    def __repr__(self) -> str:
        lines = [f"{type(self).__name__}("]
        for name, m in self._modules.items():
            for line in repr(m).split("\n"):
                lines.append(f"  ({name}): {line}" if line and not lines[-1].endswith("(") else f"    {line}")
        lines.append(")")
        return "\n".join(lines)


class Sequential(Module):
    """Apply a sequence of modules in order — handy for MLPs and simple CNNs."""

    def __init__(self, *layers: Module) -> None:
        super().__init__()
        for i, layer in enumerate(layers):
            setattr(self, f"layer_{i}", layer)
        self._ordered: List[Module] = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self._ordered:
            x = layer(x)
        return x
