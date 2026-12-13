from collections.abc import Callable

from tensor import Tensor


def checkpoint(f: Callable[..., Tensor], *inputs: Tensor) -> Tensor:
    out = f(*[Tensor(x.data) for x in inputs])  # no requires_grad, so no graph

    def vjp(g):
        fresh = [Tensor(x.data, requires_grad=True) for x in inputs]
        (f(*fresh) * g).sum().backward()  # seeds the inner graph with g
        return tuple(x.grad for x in fresh)

    return Tensor(out.data, parents=inputs, vjp=vjp)
