"""Exercise 15.8 (optional, hard): two versions of one model. Where do they part?"""
import torch
from torch import Tensor, nn


@torch.no_grad()
def first_difference(ours: nn.Module, theirs: nn.Module, x: Tensor, tolerance: float = 1e-5) -> str | None:
    """The name of the first module, in the order in which the modules FINISH, whose output differs. None: no difference.

    Both have the same modules, by name (named_modules). Only modules that return one tensor count. The whole model has the name "".
    A module can be used several times: compare each use. If one version uses a module more often, or in another order, or gives
    another shape, that is a difference too: return the name that OURS has at this place ("" if ours has no more).
    Two nan at the same place are equal. Both models end in the mode they had, without hooks.
    A model may change its input in place: both must get the same x, and x stays as it was.
    """
    def record(model: nn.Module) -> list[tuple[str, Tensor]]:
        seen: list[tuple[str, Tensor]] = []
        hooks = [m.register_forward_hook(lambda m, i, out, name=name: seen.append((name, out.clone())) if isinstance(out, Tensor) else None)
                 for name, m in model.named_modules()]
        mode = {m: m.training for m in model.modules()}
        try:
            model.eval()
            model(x.clone())
        finally:
            for hook in hooks:
                hook.remove()
            for m, training in mode.items():
                m.training = training
        return seen

    a, b = record(ours), record(theirs)
    for i in range(max(len(a), len(b))):
        if i >= len(a) or i >= len(b):
            return a[i][0] if i < len(a) else ""
        (name, u), (other, v) = a[i], b[i]
        if name != other or u.shape != v.shape or not torch.allclose(u, v, rtol=0, atol=tolerance, equal_nan=True):
            return name
    return None
