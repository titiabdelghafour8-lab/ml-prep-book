"""Tests for chapter 15. They need PyTorch, and no GPU."""
import copy
import math
import time

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402


# ---------------------------------------------------------------- 15.2
class Shares(nn.Module):
    """Row 1 gives something to row 3, and rows 4 and 5 are averaged."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(4, 3)

    def forward(self, x):
        h = self.layer(x)
        extra = torch.zeros_like(h)
        extra[3, 0] = 1e-3 * h[1, 0]
        extra[4:6] = h[4:6].mean(0)
        return h + extra


def test_ex2_influence():
    from ex2_influence import influence

    torch.manual_seed(0)
    x, other = torch.randn(6, 4), torch.randn(6, 4)
    own = torch.eye(6, dtype=torch.bool)
    want = own.clone()
    want[3, 1] = want[4, 5] = want[5, 4] = True
    keep = x.clone()
    assert torch.equal(influence(Shares(), x, other), want), "row i: who is changed, column j: who causes it"
    assert torch.equal(x, keep)
    assert torch.equal(influence(Shares(), x, other, tolerance=0.1)[3], own[3]), "the tolerance"
    same_row = other.clone()
    same_row[2] = x[2]
    assert not influence(Shares(), x, same_row)[2, 2]

    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Tanh(), nn.Linear(8, 2))
    before = copy.deepcopy(model.state_dict())
    assert influence(model, x, other).all() and model.training, "batch normalization mixes while training"
    assert all(torch.equal(a, b) for a, b in zip(before.values(), model.state_dict().values())), "the running averages have moved"
    model.eval()
    assert torch.equal(influence(model, x, other), own) and not model.training
    assert all(torch.equal(a, b) for a, b in zip(before.values(), model.state_dict().values()))

    drop = nn.Sequential(nn.Linear(4, 50), nn.Dropout(0.5), nn.Linear(50, 5))
    torch.manual_seed(5)
    next_numbers = torch.rand(3)
    torch.manual_seed(5)
    assert torch.equal(influence(drop, x, other), own), "dropout is no influence"
    assert torch.equal(torch.rand(3), next_numbers), "the random numbers of the program go on as before"

    x = torch.tensor([[-1.0], [1.0]])
    assert torch.equal(influence(nn.ReLU(inplace=True), x, torch.ones(2, 1)), torch.tensor([[True, False], [False, False]]))
    assert x.tolist() == [[-1], [1]], "the model changes its input in place: give it a copy"

    class OneOfMany(nn.Module):
        def forward(self, x):
            out = x.repeat(1, 100)
            out[0, 7] = out[0, 7] + 3e-6 * x[1, 0]
            return out

    big = torch.zeros(3, 4), torch.ones(3, 4)
    assert influence(OneOfMany(), *big)[0, 1], "one score of many is enough"
    numbers = nn.Sequential(nn.Embedding(9, 4), nn.Flatten(), nn.Linear(12, 2))
    assert torch.equal(influence(numbers, torch.randint(4, (5, 3)), 4 + torch.randint(4, (5, 3))), torch.eye(5, dtype=torch.bool))


# ---------------------------------------------------------------- 15.3
class Parts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b, self.c, self.d, self.e, self.f = (nn.Parameter(torch.ones(2, 2)) for _ in range(6))
        self.tiny = nn.Parameter(torch.ones(2, 2))

    def forward(self, x):
        return x @ self.a @ self.b @ self.c + torch.relu(-1 - (x @ self.d) ** 2) + 1e-20 * x @ self.tiny


def test_ex3_idle():
    from ex3_idle import idle_weights

    torch.manual_seed(0)
    model = Parts()
    model.b.requires_grad_(False)
    model.e.requires_grad_(False)
    optimizer = torch.optim.SGD([{"params": [model.a, model.d, model.e, model.tiny], "lr": 0.1}, {"params": [model.c, model.b], "lr": 0.0}])
    before = copy.deepcopy(model.state_dict())
    loss = model(torch.randn(3, 2)).sum()
    model.a.grad = torch.full((2, 2), 7.0)
    want = {"b": "frozen", "c": "rate is 0", "d": "gradient is 0", "e": "frozen", "f": "not in the optimizer"}
    assert idle_weights(model, optimizer, loss) == want, "a very small gradient is not 0"
    assert torch.equal(model.a.grad, torch.full((2, 2), 7.0)) and model.c.grad is None, "no .grad may change"
    assert all(torch.equal(a, b) for a, b in zip(before.values(), model.state_dict().values()))
    loss.backward()  # the graph is still there

    optimizer.add_param_group({"params": [model.f], "lr": 0.1})
    assert idle_weights(model, optimizer, model(torch.randn(3, 2)).sum())["f"] == "not used"
    optimizer.param_groups[1]["lr"], optimizer.param_groups[2]["lr"] = 0.1, 0.0
    assert idle_weights(model, optimizer, model(torch.randn(3, 2)).sum())["f"] == "rate is 0", "the first reason that is true"
    frozen = nn.Linear(2, 2)
    for p in frozen.parameters():
        p.requires_grad_(False)
    x = torch.ones(1, 2, requires_grad=True)
    assert idle_weights(frozen, torch.optim.SGD(frozen.parameters(), lr=0.1), frozen(x).sum()) == {"weight": "frozen", "bias": "frozen"}
    table = nn.Embedding(9, 2)
    assert idle_weights(table, torch.optim.SGD(table.parameters(), lr=0.1), table(torch.tensor([1, 4])).sum()) == {}, "some rows learn"
    healthy = nn.Linear(3, 2)
    assert idle_weights(healthy, torch.optim.AdamW(healthy.parameters()), healthy(torch.randn(4, 3)).square().sum()) == {}


# ---------------------------------------------------------------- 15.4
class Average(nn.Module):
    """The output at place t is the mean of the places up to t + ahead. `leak` opens one more path."""

    def __init__(self, places: int, ahead: int = 0, leak: tuple[int, int] | None = None, size: float = 1e-4) -> None:
        super().__init__()
        table = torch.tril(torch.ones(places, places), diagonal=ahead)
        table = table / table.sum(1, keepdim=True)
        if leak:
            table[leak] += size
        self.register_buffer("table", table)
        self.layer = nn.Linear(3, 4)
        self.last = nn.Linear(4, 2)

    def forward(self, x):
        return self.last(torch.tanh(self.table @ self.layer(x)))


def test_ex4_ahead():
    from ex4_ahead import looks_ahead

    torch.manual_seed(1)
    x = torch.randn(3, 6, 3)
    keep = x.clone()
    assert looks_ahead(Average(6), x) == []
    assert looks_ahead(Average(6, leak=(1, 4)), x) == [(1, 4)] and looks_ahead(Average(6, leak=(0, 5), size=1e-6), x) == [(0, 5)]
    assert looks_ahead(Average(6, leak=(4, 1)), x) == [], "the past is allowed"
    assert looks_ahead(Average(6, ahead=2), x, allowed=2) == []
    assert looks_ahead(Average(6, ahead=2), x, allowed=1) == [(t, t + 2) for t in range(4)]
    assert looks_ahead(Average(6, ahead=1), x) == [(t, t + 1) for t in range(5)]

    class Chances(nn.Module):
        def forward(self, x):
            return torch.softmax(x.cumsum(1).flip(1).cumsum(1).flip(1), dim=2)  # the sum of the outputs is always 1

    assert looks_ahead(Chances(), x) == [(t, s) for t in range(6) for s in range(t + 1, 6)], "a plain sum of the outputs hides it"

    class LastExample(nn.Module):
        def forward(self, x):
            out = x.clone()
            out[2, 0] = out[2, 0] + x[2, 3]
            return out

    assert looks_ahead(LastExample(), x) == [(0, 3)], "look at all examples"

    class OneCorner(nn.Module):
        def forward(self, x):
            out = x[:, :, :2].clone()
            out[:, 0, 1] = out[:, 0, 1] + x[:, 2, 2]
            return out

    assert looks_ahead(OneCorner(), x) == [(0, 2)], "all outputs and all features"

    class Fixed(nn.Module):
        def forward(self, x):
            return torch.ones(3, 6, 1, requires_grad=True) * 2

    assert looks_ahead(Fixed(), x) == []
    assert looks_ahead(nn.Sequential(nn.ReLU(inplace=True), Average(6, ahead=1)), x.abs()) == [(t, t + 1) for t in range(5)], "in place"
    model = Average(6)
    looks_ahead(model, x)
    assert torch.equal(x, keep) and not x.requires_grad and x.grad is None and all(p.grad is None for p in model.parameters())


# ---------------------------------------------------------------- 15.5
def flats(n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, generator=g, dtype=torch.float64) * torch.tensor([30.0, 1, 2, 5]) + torch.tensor([90.0, 3, 2, 10])
    return x, x[:, 0] / 30 + 0.5 * x[:, 1] * x[:, 2] / 3


def test_ex5_repair():
    from ex5_repair import Prices

    x, y = flats(70)
    p = Prices(x, y)
    net = copy.deepcopy(p.model)
    scaled = (x - x.mean(0)) / x.std(0)
    assert p.predict(x).shape == (70,)
    assert torch.allclose(p.predict(x), net(scaled)[:, 0])
    assert torch.allclose(p.predict(x[:1]), net(scaled[:1])[:, 0]) and p.predict(x[:1]).shape == (1,), "one flat"
    assert torch.allclose(p.predict(x[:10] + 50), net((x[:10] + 50 - x.mean(0)) / x.std(0))[:, 0]), "other flats, the same scale"

    twin = torch.optim.AdamW(net.parameters(), lr=1e-2)
    for q in p.model.parameters():
        q.grad = torch.ones_like(q)
    for _ in range(3):  # one batch with all flats: the order does not matter
        loss = ((net(scaled)[:, 0] - y) ** 2).mean()
        twin.zero_grad()
        loss.backward()
        twin.step()
        p.one_pass(batch=100)
        assert all(torch.allclose(a, b, atol=1e-9) for a, b in zip(p.model.parameters(), net.parameters()))

    seen = []
    hook = p.model[0].register_forward_hook(lambda m, i, o: seen.append(i[0].detach().clone()))
    p.one_pass(batch=32)
    p.one_pass(batch=32)
    hook.remove()
    assert [len(s) for s in seen] == [32, 32, 6] * 2
    first, second = torch.cat(seen[:3]), torch.cat(seen[3:])
    assert torch.allclose(first.sort(0).values, scaled.sort(0).values) and not torch.allclose(first, second), "every flat once, in a new order"

    want = ((p.predict(x) - y) ** 2).mean().item()
    assert all(p.error(x, y, batch) == pytest.approx(want) for batch in (1, 9, 32, 70, 500))
    x, y = flats(600, 1)
    p = Prices(x, y)
    for _ in range(40):
        p.one_pass()
    assert p.error(*flats(300, 2)) < 0.03 * y.var().item()


# ---------------------------------------------------------------- 15.6
def test_ex6_gain():
    from ex6_seeds import gain

    old, new = {0: 1.80, 1: 1.84, 2: 1.82, 7: 9.0}, {2: 1.80, 0: 1.79, 1: 1.81, 5: -9.0}
    mean, low, high = gain(old, new)  # differences 0.01, 0.03, 0.02
    assert (mean, low, high) == pytest.approx((0.02, 0.02 - 4.303 * 0.01 / 3**0.5, 0.02 + 4.303 * 0.01 / 3**0.5))
    many = {s: float(s % 2) for s in range(11)}
    mean, low, _ = gain(many, dict.fromkeys(range(11), 0.0))
    assert mean == pytest.approx(5 / 11) and mean - low == pytest.approx(2.262 * (30 / 11 / 10) ** 0.5 / 11**0.5), "11 seeds: the factor of 10"
    for bad in ((old, {0: 1.0}), ({}, {}), (old, {**new, 1: math.nan}), ({**old, 7: math.nan}, new), (old, {**new, 5: math.nan})):
        with pytest.raises(ValueError):
            gain(*bad)


def test_ex6_needed():
    from ex6_seeds import FACTOR, seeds_needed

    assert seeds_needed(0.005, 0.004) == 15 and seeds_needed(0.01, 0.1) == 2 and seeds_needed(0.0, 0.001) == 2
    assert seeds_needed(1.0, 0.1) is None
    for smallest in (0.0055, 0.006, 0.009, 0.02, 0.05):
        n = seeds_needed(0.01, smallest)
        assert (FACTOR[n] + 0.84) * 0.01 / n**0.5 <= smallest and all((FACTOR[k] + 0.84) * 0.01 / k**0.5 > smallest for k in FACTOR if k < n)


# ---------------------------------------------------------------- 15.8
class Twice(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first, self.shared, self.drop, self.last = nn.Linear(4, 4), nn.Linear(4, 4), nn.Dropout(0.5), nn.Linear(4, 2)
        self.extra, self.scale = 0, 1.0

    def forward(self, x):
        h = torch.tanh(self.first(x))
        h = self.shared(torch.tanh(self.shared(h)) * self.scale)
        for _ in range(self.extra):
            self.shared(h)
        return self.last(self.drop(h))


def test_ex8_first_difference():
    from ex8_first_difference import first_difference

    torch.manual_seed(0)
    x, a = torch.randn(5, 4), Twice()
    assert first_difference(a, copy.deepcopy(a), x) is None and a.training, "no dropout, and back to the old mode"
    a.shared.eval()
    for name in ("first", "shared", "last"):
        b = copy.deepcopy(a)
        getattr(b, name).bias.data[0] += 0.01
        assert first_difference(a, b, x) == name and first_difference(a, b, x, tolerance=10.0) is None
    b = copy.deepcopy(a)
    b.scale = 1.1
    assert first_difference(a, b, x) == "shared", "only the second use is different"
    b = copy.deepcopy(a)
    b.extra = 1
    assert first_difference(a, b, x) == "drop" and first_difference(b, a, x) == "shared"
    c, d = nn.Sequential(nn.Linear(4, 4), nn.ReLU()), nn.Sequential(nn.Linear(4, 4), nn.Tanh())
    d[0].load_state_dict(c[0].state_dict())
    assert first_difference(c, d, x) == "1"

    relu, nothing, low = nn.Sequential(nn.ReLU(inplace=True)), nn.Sequential(nn.Identity()), torch.tensor([[-1.0]])
    assert first_difference(relu, nothing, low) == first_difference(nothing, relu, low) == "0", "both must get the same input"
    assert low.item() == -1

    class Ends(Twice):
        def forward(self, x):
            return super().forward(x) + 1

    e = Ends()
    e.load_state_dict(a.state_dict())
    assert first_difference(a, e, x) == "", "the difference is in the model itself"
    b = copy.deepcopy(a)
    a.first.weight.data[0, 0] = b.first.weight.data[0, 0] = math.nan
    assert first_difference(a, b, x) is None
    b.first.bias.data[1] = math.nan
    assert first_difference(a, b, x) == "first"

    class Pair(nn.Module):
        def forward(self, x):
            return x, x

    class Mixed(nn.Module):
        def __init__(self, shift):
            super().__init__()
            self.layer, self.pair, self.act, self.shift = nn.Linear(4, 4), Pair(), nn.ReLU(inplace=True), shift

        def forward(self, x):
            if self.shift is None:
                raise RuntimeError("broken")
            return self.act(self.layer(self.pair(x)[0]) + self.shift)

    u, v = Mixed(0.0), Mixed(0.0)
    v.load_state_dict(u.state_dict())
    assert first_difference(u, v, x) is None, "a module that returns a tuple does not count"
    v.shift = 0.5
    assert first_difference(u, v, x) == "act"
    v.shift = None
    with pytest.raises(RuntimeError):
        first_difference(u, v, x)
    assert not any(m._forward_hooks for m in [*u.modules(), *v.modules()]) and v.training, "clean up also after an error"

    class InPlace(nn.Module):
        def __init__(self, bias):
            super().__init__()
            self.layer, self.act = nn.Linear(4, 4), nn.Hardtanh(-1e-3, 1e-3, inplace=True)
            nn.init.constant_(self.layer.bias, bias)

        def forward(self, x):
            return self.act(self.layer(x))

    m, n = InPlace(5.0), InPlace(9.0)
    n.layer.weight.data.copy_(m.layer.weight.data)
    assert first_difference(m, n, x / 100) == "layer", "keep a copy: the next module changes the output in place"
    assert not any(m._forward_hooks for m in [*a.modules(), *b.modules()]) and not a.shared.training and a.first.training


# ---------------------------------------------------------------- challenge
def test_challenge15():
    from challenge15 import diagnose
    from patients15 import PATIENTS
    from places import split_names

    names = split_names()[0]
    start = time.perf_counter()
    wrong = []
    for number, (patient, illness) in enumerate(PATIENTS):
        for seed in (0, 1):
            said = diagnose(lambda names, steps=2000: patient(names, steps, seed), names)
            if said != illness:
                wrong.append(f"patient {number}: you said {said!r}")
    assert not wrong, "; ".join(wrong)
    took = time.perf_counter() - start
    assert took < 60, f"all right, but {took:.0f} seconds for all patients. 60 are allowed: use a part of the names"
