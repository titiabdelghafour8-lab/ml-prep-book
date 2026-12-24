"""Tests for chapter 14. They need PyTorch, and no GPU."""
import copy
import math
import re

import numpy as np
import pytest
from used import names_used

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402


# ---------------------------------------------------------------- 14.2
def test_ex2_gain():
    from ex2_gain import keeping_gain

    relu = lambda a: np.maximum(a, 0)
    for size in (0.01, 1.0, 30.0):
        assert keeping_gain(relu, size) == pytest.approx(2**0.5, rel=1e-3)
        assert keeping_gain(lambda a: a, size) == pytest.approx(1, rel=1e-3)
        assert keeping_gain(lambda a: np.where(a > 0, a, 0.2 * a), size) == pytest.approx((2 / 1.04) ** 0.5, rel=1e-3)
    rng = np.random.default_rng(0)
    for act, size in ((np.tanh, 0.65), (np.tanh, 0.2), (np.arctan, 0.8), (lambda a: a * (a > -1), 1.0)):
        gain = keeping_gain(act, size)
        assert keeping_gain(act, size) == gain
        h = size * rng.normal(size=(4000, 500))
        w = gain / 500**0.5 * rng.normal(size=(500, 500))
        assert np.sqrt((act(h @ w) ** 2).mean()) == pytest.approx(size, rel=0.02)
    assert keeping_gain(np.tanh, 0.6514) == pytest.approx(5 / 3, rel=2e-3)
    with pytest.raises(ValueError):
        keeping_gain(np.tanh, 1.0)


# ---------------------------------------------------------------- 14.3
def test_ex3_layer_norm():
    from ex3_norms import LayerNorm

    torch.manual_seed(0)
    ours, theirs = LayerNorm(6).double(), nn.LayerNorm(6).double()
    assert {n: tuple(p.shape) for n, p in ours.named_parameters()} == {"scale": (6,), "shift": (6,)}
    with torch.no_grad():
        ours.scale.copy_(torch.arange(6.0) - 1), ours.shift.fill_(0.3)
        theirs.weight.copy_(ours.scale), theirs.bias.copy_(ours.shift)
    for shape in ((4, 6), (1, 6), (2, 3, 5, 6)):
        x = (5 + 0.01 * torch.randn(shape, dtype=torch.float64)).requires_grad_()
        assert torch.allclose(ours(x), theirs(x), atol=1e-9)
        ours.eval()
        assert torch.allclose(ours(x), theirs(x), atol=1e-9), "the same in use"
        ours.train()
        a, b = (torch.autograd.grad((m(x) ** 3).sum(), x)[0] for m in (ours, theirs))
        assert torch.allclose(a, b, atol=1e-6)


def test_ex3_batch_norm():
    from ex3_norms import BatchNorm

    torch.manual_seed(1)
    ours, theirs = BatchNorm(5).double(), nn.BatchNorm1d(5).double()
    assert {n for n, _ in ours.named_parameters()} == {"scale", "shift"}
    assert set(ours.state_dict()) == {"scale", "shift", "mean", "var"} and ours.mean.dtype == torch.float64
    for i in range(6):
        x = (torch.randn(3 + i, 5, dtype=torch.float64) * (i + 1) - i).requires_grad_()
        a, b = ours(x), theirs(x)
        assert torch.allclose(a, b, atol=1e-9)
        a, b = (torch.autograd.grad((v**3).sum(), x)[0] for v in (a, b))
        assert torch.allclose(a, b, atol=1e-7), "the gradient goes through mean and variance"
        assert torch.allclose(ours.mean, theirs.running_mean) and torch.allclose(ours.var, theirs.running_var)
        assert not ours.mean.requires_grad and not ours.var.requires_grad and ours.var.grad_fn is None
    ours.eval(), theirs.eval()
    before = copy.deepcopy(ours.state_dict())
    for n in (1, 7):
        x = torch.randn(n, 5, dtype=torch.float64)
        assert torch.allclose(ours(x), theirs(x), atol=1e-9)
    assert all(torch.equal(before[k], v) for k, v in ours.state_dict().items())
    ours.train()
    with pytest.raises(ValueError):
        ours(torch.randn(1, 5, dtype=torch.float64))
    assert all(torch.equal(before[k], v) for k, v in ours.state_dict().items())


# ---------------------------------------------------------------- 14.4
def test_ex4_steps():
    from ex4_steps import step_sizes

    torch.manual_seed(2)
    model = nn.Sequential(nn.Embedding(7, 4), nn.Flatten(), nn.Linear(8, 5), nn.LayerNorm(5), nn.Linear(5, 3), nn.Linear(3, 3), nn.Linear(3, 2))
    model[4].weight.requires_grad_(False)
    with torch.no_grad():
        model[5].weight.zero_(), model[6].weight.zero_()
    old = {n: p.detach().clone() for n, p in model.named_parameters()}
    calls = []

    def step() -> None:
        calls.append(1)
        with torch.no_grad():
            model[0].weight *= 1.1
            model[2].weight += 0.5
            model[6].weight += 1e-8

    out = step_sizes(model, step)
    assert len(calls) == 1 and set(out) == {"0.weight", "2.weight", "5.weight", "6.weight"}
    assert out["0.weight"] == pytest.approx(0.1, rel=1e-4) and out["5.weight"] == 0 and out["6.weight"] == math.inf
    assert out["2.weight"] == pytest.approx(0.5 / old["2.weight"].square().mean().sqrt().item(), rel=1e-4)
    assert all(type(v) is float for v in out.values())


def test_ex4_large_numbers():
    from ex4_steps import step_sizes

    for dtype, value in ((torch.float16, 5e4), (torch.bfloat16, 1e30), (torch.float32, 1e30), (torch.float32, 1e-30)):
        model = nn.Linear(2, 1, bias=False).to(dtype)
        nn.init.constant_(model.weight, value)
        out = step_sizes(model, lambda: model.weight.data.mul_(0.5))
        assert out == {"weight": pytest.approx(0.5, rel=1e-3)}, f"{dtype}: the squares do not fit"


# ---------------------------------------------------------------- 14.5
@pytest.mark.parametrize("losses, patience, want", [
    ([3.0, 2.0, 2.5, 2.0, 1.0], 2, (2.0, 2, 4)), ([3.0, 2.0, 2.5, 1.9, 5.0, 5.0, 0.0], 2, (1.9, 4, 6)),
    ([3.0, 2.0, 1.0], 1, (1.0, 3, 3)), ([math.nan, 4.0, math.nan, math.nan, 1.0], 2, (4.0, 2, 4)), ([1.0, 1.0], 5, (1.0, 1, 2)),
    ([math.nan, 2.0, 1.0], 2, (1.0, 3, 3)), ([math.nan, 3.0, 3.0, 2.0], 3, (2.0, 4, 4))])
def test_ex5_best(losses, patience, want):
    from ex5_best import train_until_best

    torch.manual_seed(3)
    model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Dropout(0.5))
    seen = []

    def train_part() -> None:
        assert all(m.training for m in model.modules()), "train in training mode"
        with torch.no_grad():
            model[0].weight.fill_(len(seen) + 1)
        model(torch.randn(6, 3))

    def judge(m: nn.Module) -> float:
        assert m is model and not any(part.training for part in m.modules()), "judge in eval mode"
        seen.append(copy.deepcopy(m.state_dict()))
        return losses[len(seen) - 1]

    loss, part = train_until_best(model, train_part, judge, len(losses), patience)
    assert (loss, part, len(seen)) == want
    assert all(torch.equal(v, seen[part - 1][k]) for k, v in model.state_dict().items()), "weights and running averages of the best part"
    assert not model.training


def test_ex5_without_a_number():
    from ex5_best import train_until_best

    for losses, asked in (([math.nan] * 4, 2), ([math.nan, math.nan, 1.0], 2), ([math.nan] * 3, 3)):
        seen = iter(losses)
        with pytest.raises(ValueError):
            train_until_best(nn.Linear(1, 1), lambda: None, lambda m: next(seen), len(losses), 2 if asked == 2 else 9)
        assert len(list(seen)) == len(losses) - asked, "nan is never better, also at the start"


# ---------------------------------------------------------------- 14.6
def test_ex6_groups():
    from ex6_groups import decay_groups

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.look, self.free = nn.Embedding(9, 6), nn.Parameter(torch.ones(4, 6))
            self.body = nn.Sequential(nn.Linear(6, 6), nn.LayerNorm(6), nn.Sequential(nn.Linear(6, 6, bias=False), nn.BatchNorm1d(6)))
            self.frozen, self.last = nn.Linear(6, 6), nn.Linear(6, 9)
            self.last.weight = self.look.weight
            self.again = self.body[0]
            self.frozen.requires_grad_(False)

    net = Net()
    first, second = groups = decay_groups(net, 0.3)
    assert first["weight_decay"] == 0.3 and second["weight_decay"] == 0
    names = {id(p): n for n, p in net.named_parameters()}
    assert sorted(names[id(p)] for p in first["params"]) == ["body.0.weight", "body.2.0.weight"]
    assert sorted(names[id(p)] for p in second["params"]) == ["body.0.bias", "body.1.bias", "body.1.weight", "body.2.1.bias",
                                                               "body.2.1.weight", "free", "last.bias", "look.weight"]
    torch.optim.AdamW(groups, lr=0.1)


# ---------------------------------------------------------------- 14.8 (optional)
def half(limit: float):
    """The gradient as a 16-bit number would keep it: too large becomes infinite, too small becomes 0."""
    def hook(g):
        g = torch.where(g.abs() > limit, torch.full_like(g, math.inf), g)
        return torch.where(g.abs() < 1e-3, torch.zeros_like(g), g)
    return hook


def test_ex8_scaler():
    from ex8_scaler import Scaler

    a, b, unused = (torch.tensor(v, requires_grad=True) for v in ([1.0, 2.0], [3.0], [1.0]))
    for p in (a, b):
        p.register_hook(half(100.0))
    optimizer = torch.optim.SGD([{"params": [a]}, {"params": [b, unused]}], lr=0.1, momentum=0.9)
    scaler = Scaler(scale=1024.0, grow_every=2)
    a.grad = torch.full((2,), 9.0)
    history = []
    for _ in range(9):
        before = [p.detach().clone() for p in (a, b)]
        ok = scaler.step(optimizer, (1e-4 * a).sum() + (0.5 * b).sum())
        history.append((ok, scaler.scale))
        assert ok or all(torch.equal(p, q) for p, q in zip((a, b), before))
        assert ok or not optimizer.state
        if ok:
            assert a.grad.tolist() == pytest.approx([1e-4] * 2) and b.grad.tolist() == pytest.approx([0.5])
            if len([h for h in history if h[0]]) == 1:
                assert a.tolist() == pytest.approx([1 - 1e-5, 2 - 1e-5], abs=1e-7), "old gradients must not count"
    # 0.5 * scale is at most 100 from a scale of 200 on: 1024, 512, 256 fail, 128 works
        if len(history) == 5:
            break
    assert history == [(False, 512.0), (False, 256.0), (False, 128.0), (True, 128.0), (True, 256.0)]
    assert not scaler.step(optimizer, (0.5 * b).sum()) and scaler.scale == 128
    assert unused.tolist() == [1.0]
    good, bad = lambda: (1e-4 * b).sum(), lambda: (b * math.inf).sum()
    rows = Scaler(scale=64.0, grow_every=2)
    seen = [(rows.step(optimizer, loss()), rows.scale) for loss in (good, bad, good, good)]
    assert seen == [(True, 64), (False, 32), (True, 32), (True, 64)], "two good steps in a row, not two in all"
    assert [(rows.step(optimizer, good()), rows.scale) for _ in range(2)] == [(True, 64), (True, 128)], "count from 0 again"
    before = a.tolist()
    assert not rows.step(optimizer, (a * torch.tensor([1e-4, math.inf])).sum()) and a.tolist() == before, "one bad entry is enough"
    low = Scaler(scale=1.0)
    assert not low.step(optimizer, (b * math.inf).sum()) and low.scale == 1


# ---------------------------------------------------------------- challenge
def tasks():
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(6000, 16, generator=rng)
    yield x, (x[:, 0] * x[:, 1] + x[:, 2] > 0).long()
    yield x, ((x[:, :4] ** 2).sum(1) > 3.4).long()
    yield x, ((x[:, 5].sin() * 2 + x[:, 6]).abs() > 1.2).long()


def chain_is_real(model, order, x) -> None:
    """Change the output of each layer. The next layer must see it, and for the last one, the scores."""
    model.eval()
    order = list({id(m): m for m in order}.values())
    seen = {}

    def watch(m, inputs):
        seen[id(m)] = inputs[0].detach().clone()

    hooks = [m.register_forward_pre_hook(watch) for m in order]
    with torch.no_grad():
        scores = model(x)
        plain = dict(seen)
        for i, m in enumerate(order):
            change = m.register_forward_hook(lambda m, inputs, out: out + torch.linspace(-1, 1, out.shape[-1]))
            now = model(x)
            change.remove()
            a, b = (scores, now) if i == len(order) - 1 else (plain[id(order[i + 1])], seen[id(order[i + 1])])
            assert not torch.allclose(a, b, atol=1e-4), f"layer {i + 2} does not see layer {i + 1}: one after the other"
    for hook in hooks:
        hook.remove()


@pytest.fixture
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)  # small tensors: several threads would only wait for each other
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("number", range(3))
def test_challenge14(number, one_thread):
    import inspect

    import challenge14

    norms = re.compile(r"torch\..*((Layer|Batch|Group|Instance|RMS|Response)Norm|(layer|batch|group|instance|rms|response)_norm)")
    assert not list(filter(norms.match, names_used(inspect.getsource(challenge14)))), "write it yourself"
    x, y = list(tasks())[number]
    torch.manual_seed(100 + number)
    model = challenge14.build()
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    deep = [m for m in layers if 32 <= m.out_features <= 64]
    assert len(deep) >= 30
    order = []
    hooks = [m.register_forward_hook(lambda m, i, o: order.append(m)) for m in deep]
    model(x[:4])
    for hook in hooks:
        hook.remove()
    assert len(set(map(id, order))) >= 30
    chain_is_real(model, order, x[:64])
    start = [m.weight.detach().clone() for m in deep]
    optimizer = challenge14.make_optimizer(model)
    rng = torch.Generator().manual_seed(number)
    model.train()
    for _ in range(400):
        rows = torch.randint(5000, (128,), generator=rng)
        loss = F.cross_entropy(model(x[rows]), y[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert all((m.weight - old).norm() > 0.02 * old.norm() for m, old in zip(deep, start)), "every layer must learn"
    model.eval()
    with torch.no_grad():
        right = (model(x[5000:]).argmax(1) == y[5000:]).float().mean().item()
    assert right > 0.86
