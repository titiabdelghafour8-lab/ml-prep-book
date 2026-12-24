"""Stream challenge 13: write your own small `torch.nn`, from an empty file. 45 minutes. No AI. The book stays closed.

Allowed: torch tensors and their gradients. Not allowed: torch.nn and torch.optim.
"""
import torch
from torch import Tensor


class Module:
    """Base class. A subclass sets its parts as attributes and writes `forward`. There is no super().__init__() to call.

    A part is a tensor with requires_grad=True, another Module, or a list or tuple of Modules.
    """

    training = True

    def __call__(self, *inputs: Tensor) -> Tensor:
        return self.forward(*inputs)

    def _inside(self) -> list[tuple[str, "Module"]]:
        found = []
        for name, value in vars(self).items():
            if isinstance(value, Module):
                found.append((name, value))
            elif isinstance(value, (list, tuple)):
                found += [(f"{name}.{i}", v) for i, v in enumerate(value) if isinstance(v, Module)]
        return found

    def named(self) -> dict[str, Tensor]:
        inside, out, seen = self._inside(), {}, set()
        for name, value in vars(self).items():
            if isinstance(value, Tensor) and value.requires_grad:
                pairs = [(name, value)]
            else:
                pairs = [(f"{path}.{n}", t) for path, part in inside
                         if path == name or path.startswith(name + ".") for n, t in part.named().items()]
            for path, tensor in pairs:
                if id(tensor) not in seen:  # not `tensor in seen`: == compares numbers
                    seen.add(id(tensor))
                    out[path] = tensor
        return out

    def train(self, mode: bool = True) -> "Module":
        self.training = mode
        for _, part in self._inside():
            part.train(mode)
        return self


class Linear(Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        self.weight = (torch.randn(outputs, inputs) / inputs**0.5).requires_grad_()
        self.bias = torch.zeros(outputs, requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight.T + self.bias


class Dropout(Module):
    def __init__(self, rate: float) -> None:
        self.rate = rate

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x
        return x * (torch.rand_like(x) >= self.rate) / (1 - self.rate)


class Momentum:
    def __init__(self, tensors: list[Tensor], rate: float, momentum: float = 0.9) -> None:
        self.tensors, self.rate, self.momentum = list(tensors), rate, momentum
        self.v = [torch.zeros_like(t) for t in self.tensors]

    def zero_grad(self) -> None:
        for t in self.tensors:
            t.grad = None

    @torch.no_grad()
    def step(self) -> None:
        for t, v in zip(self.tensors, self.v):
            if t.grad is not None:
                v.mul_(self.momentum).add_(t.grad)
                t.sub_(self.rate * v)
