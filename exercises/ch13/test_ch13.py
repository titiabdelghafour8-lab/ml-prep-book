"""Tests for chapter 13. They need PyTorch (Section 13.1), and no GPU."""
import copy
import inspect
import math
import warnings
import weakref

import pytest
from used import names_used

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


def same(a: torch.Tensor, b: torch.Tensor, tolerance: float = 1e-10) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.allclose(a, b, rtol=0, atol=tolerance)


# ---------------------------------------------------------------- 13.2
def test_ex2_parts():
    from ex2_modules import Affine, Lookup

    torch.manual_seed(0)
    look, layer = Lookup(6, 3), Affine(400, 50)
    used = names_used(inspect.getsource(inspect.getmodule(Affine)))
    assert not [n for n in used if n.startswith(("torch.nn.functional.", "torch.nn.Linear", "torch.nn.Embedding"))], "write it yourself"
    assert {n: tuple(p.shape) for n, p in look.named_parameters()} == {"table": (6, 3)}
    assert {n: tuple(p.shape) for n, p in layer.named_parameters()} == {"weight": (50, 400), "bias": (50,)}
    assert not any(isinstance(m, (nn.Linear, nn.Embedding)) for m in (*look.modules(), *layer.modules()))
    assert layer.weight.std().item() == pytest.approx(1 / 20, rel=0.05) and layer.bias.abs().max() == 0
    assert Lookup(300, 200).table.std().item() == pytest.approx(1, rel=0.05)
    x = torch.tensor([[[1, 1], [5, 0]]])
    assert look(x).shape == (1, 2, 2, 3) and torch.equal(look(x)[0, 1, 0], look.table[5])
    look(x).sum().backward()
    assert look.table.grad[:, 0].tolist() == [1, 2, 0, 0, 0, 1]
    v = torch.randn(2, 7, 400)
    assert torch.allclose(layer(v), F.linear(v, layer.weight, layer.bias), atol=1e-5)


def test_ex2_tied():
    from ex2_modules import TiedModel

    torch.manual_seed(1)
    model = TiedModel(9, 4, 5).double()
    assert model.bias.abs().max() == 0 and model.first.bias.abs().max() == 0, "zeros at the start"
    names = {"look.table": (9, 5), "first.weight": (5, 20), "first.bias": (5,), "bias": (9,)}
    assert {n: tuple(p.shape) for n, p in model.named_parameters()} == names
    assert {n: tuple(p.shape) for n, p in model.state_dict().items()} == names, "one table, saved once"
    model.load_state_dict({n: torch.randn(s, dtype=torch.float64) for n, s in names.items()})
    x, y = torch.randint(9, (11, 4)), torch.randint(9, (11,))
    q = {n: p.detach().clone().requires_grad_() for n, p in model.named_parameters()}
    h = torch.tanh(F.embedding(x, q["look.table"]).reshape(11, 20) @ q["first.weight"].T + q["first.bias"])
    expected = h @ q["look.table"].T + q["bias"]
    assert same(model(x), expected)
    F.cross_entropy(expected, y).backward()
    F.cross_entropy(model(x), y).backward()
    for name, p in model.named_parameters():
        assert same(p.grad, q[name].grad), name
    twin = copy.deepcopy(model)
    with torch.no_grad():
        twin.look.table += 1
    assert not same(twin(x), model(x)) and same(model(x), expected)


# ---------------------------------------------------------------- 13.3
class Watched(nn.Module):
    """Two parts with dropout. It notes how it was called."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.5))
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(8, 3))
        self.recorded, self.fail = [], False

    def forward(self, x):
        if self.fail:
            raise RuntimeError("planned")
        out = self.head(self.body(x))
        self.recorded.append(out.requires_grad)
        return out


@pytest.mark.parametrize("device", DEVICES)
def test_ex3_evaluate(device):
    from ex3_evaluate import evaluate

    torch.manual_seed(2)
    model = Watched().to(device)
    x, y = torch.randn(23, 4), torch.randint(3, (23,))
    model.train()
    model.body.eval()  # a frozen part
    model.body[1].train()
    modes = [m.training for m in model.modules()]
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    with torch.no_grad():
        scores = (x.to(device) @ model.body[0].weight.T + model.body[0].bias) @ model.head[1].weight.T + model.head[1].bias
        scores = scores.cpu()
    batches = ((x[a:b], y[a:b]) for a, b in ((0, 10), (10, 20), (20, 22), (22, 23)))
    loss, accuracy = evaluate(model, batches)
    assert type(loss) is float and type(accuracy) is float
    assert loss == pytest.approx(F.cross_entropy(scores, y).item(), abs=1e-5)
    assert accuracy == pytest.approx((scores.argmax(1) == y).float().mean().item(), abs=1e-6)
    assert [m.training for m in model.modules()] == modes
    assert not any(model.recorded), "no history for gradients"
    assert torch.is_grad_enabled() and all((p.grad == 1).all() for p in model.parameters())
    model.fail = True
    with pytest.raises(RuntimeError, match="planned"):
        evaluate(model, [(x, y)])
    assert [m.training for m in model.modules()] == modes, "also after an exception"
    assert torch.is_grad_enabled(), "after an exception, gradients are recorded as before"
    model.fail = False
    with torch.no_grad():
        evaluate(model, [(x, y)])
        assert not torch.is_grad_enabled(), "whoever switched them off before, still has them off"
    for empty in ([], iter([])):
        with pytest.raises(ValueError):
            evaluate(model, empty)
    assert [m.training for m in model.modules()] == modes


@pytest.mark.parametrize("device", DEVICES)
def test_ex3_unusual_models(device):
    from ex3_evaluate import evaluate

    x, y = torch.zeros(2, 2), torch.tensor([0, 1])
    for model in (nn.Identity(), nn.BatchNorm1d(2, affine=False).to(device)):  # no parameters. The second one has buffers
        assert evaluate(model, [(x, y)]) == pytest.approx((math.log(2), 0.5)), "a model without parameters"
        with pytest.raises(ValueError):
            evaluate(model, [])
    half = nn.Linear(2, 2, bias=False).half().to(device)
    x, y = torch.zeros(100_000, 2).half(), torch.arange(100_000) % 2
    for size in (100_000, 30_000):
        assert evaluate(half, zip(x.split(size), y.split(size))) == pytest.approx((math.log(2), 0.5), abs=1e-4), "16 bits: the sum is too large"
    double = nn.Linear(2, 2, bias=False).double()
    x = torch.randn(9, 2).double()
    assert evaluate(double, [(x, y[:9])])[0] == pytest.approx(F.cross_entropy(double(x), y[:9]).item(), abs=1e-14), "64 bits stay 64 bits"


# ---------------------------------------------------------------- 13.4
def reference(model, x):
    for layer in model.layers:
        x = torch.tanh(x @ layer.weight.T + layer.bias)
    return x @ model.last.weight.T + model.last.bias


def test_ex4_repair():
    from ex4_repair import Net, accuracy, step

    torch.manual_seed(3)
    model = Net(4, 16, 3, depth=3, drop=0.0).double()
    assert sum(p.numel() for p in model.parameters()) == 4 * 16 + 16 + 2 * (16 * 16 + 16) + 16 * 3 + 3, "all layers must be found"
    x, y = torch.randn(40, 4, dtype=torch.float64), torch.randint(3, (40,))
    assert same(model(x), reference(model, x)), "return the scores"
    twin = copy.deepcopy(model)
    ours, theirs = (torch.optim.SGD(m.parameters(), lr=0.3) for m in (model, twin))
    for p in model.parameters():
        p.grad = torch.ones_like(p)  # left over from something else
    for i in range(3):
        rows = slice(10 * i, 10 * i + 10)
        loss = F.cross_entropy(reference(twin, x[rows]), y[rows])
        theirs.zero_grad()
        loss.backward()
        theirs.step()
        got = step(model, ours, x[rows], y[rows])
        assert type(got) is float and got == pytest.approx(loss.item(), abs=1e-10)
        assert all(same(a, b) for a, b in zip(model.parameters(), twin.parameters())), f"step {i + 1}"

    dropping = Net(4, 16, 3, depth=2, drop=0.6).double()
    dropping.train()
    assert not same(dropping(x), dropping(x)), "dropout must work while training"
    want = (reference(dropping, x).argmax(1) == y).double().mean().item()
    for _ in range(5):
        assert accuracy(dropping, x, y) == pytest.approx(want), "no dropout in real use"
        assert dropping.training and not same(dropping(x), dropping(x)), "back to training mode"


# ---------------------------------------------------------------- 13.5
class Token:
    """Lives as long as the graph that holds it."""


class Watch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, model):
        ctx.token = Token()
        model.graphs.append([weakref.ref(ctx.token), False])
        ctx.used = model.graphs[-1]
        return h.clone()

    @staticmethod
    def backward(ctx, g):
        ctx.used[1] = True
        return g, None


class EveryPlace(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.look, self.last, self.graphs = nn.Embedding(7, 5), nn.Linear(5, 7), []
        self.watched = True

    def forward(self, x):
        assert not self.watched or all(done or token() is None for token, done in self.graphs), "one graph at a time"
        return self.last(torch.tanh(Watch.apply(self.look(x), self)))


def test_ex5_accumulate():
    from ex5_accumulate import IGNORE, large_step

    torch.manual_seed(4)
    batches = [(torch.randint(7, (n, t)), torch.randint(7, (n, t))) for n, t in ((4, 6), (3, 2), (2, 9), (1, 4))]
    batches[0][1][:, 1:] = IGNORE  # 4 of 24 count
    batches[3][1][:] = IGNORE  # none counts
    model = EveryPlace().double()
    twin = copy.deepcopy(model)
    twin.watched = False  # the comparison takes all batches at once
    ours, theirs = (torch.optim.AdamW(m.parameters(), lr=0.1) for m in (model, twin))
    for p in model.parameters():
        p.grad = torch.full_like(p, 5.0)
    for _ in range(2):
        scores = torch.cat([twin(x).flatten(0, 1) for x, _ in batches])
        loss = F.cross_entropy(scores, torch.cat([y.flatten() for _, y in batches]))
        theirs.zero_grad()
        loss.backward()
        theirs.step()
        got = large_step(model, ours, batches)
        assert type(got) is float and got == pytest.approx(loss.item(), abs=1e-10)
        assert all(same(a, b) for a, b in zip(model.parameters(), twin.parameters()))
        assert all(same(a.grad, b.grad) for a, b in zip(model.parameters(), twin.parameters()))
    assert len(model.graphs) <= 8, "one pass through the model for each batch"


# ---------------------------------------------------------------- 13.6
def test_ex6_pad():
    from ex6_pad import pad

    names = [torch.tensor(n, dtype=torch.int64) for n in ([5, 3, 9], [], [7], [1, 1, 1])]
    x, y = pad(names)
    assert x.dtype == y.dtype == torch.int64
    assert x.tolist() == [[0, 5, 3, 9], [0, 0, 0, 0], [0, 7, 0, 0], [0, 1, 1, 1]]
    assert y.tolist() == [[5, 3, 9, 0], [0, -100, -100, -100], [7, 0, -100, -100], [1, 1, 1, 0]]
    assert [n.tolist() for n in names] == [[5, 3, 9], [], [7], [1, 1, 1]]
    x, y = pad([torch.tensor([], dtype=torch.int64)])
    assert x.tolist() == [[0]] and y.tolist() == [[0]]
    loader = torch.utils.data.DataLoader(names, batch_size=3, collate_fn=pad)
    assert [tuple(x.shape) for x, _ in loader] == [(3, 4), (1, 4)]


# ---------------------------------------------------------------- 13.8 (optional)
def test_ex8_own_operation(monkeypatch):
    from ex8_own_operation import SoftmaxLoss

    def forbidden(*a, **k):
        raise AssertionError("write it yourself")

    torch.manual_seed(5)
    scores, y = (3 * torch.randn(6, 4, dtype=torch.float64)).requires_grad_(), torch.tensor([0, 3, 3, 1, 2, 0])
    want = F.cross_entropy(scores, y)
    grad = torch.autograd.grad(want, scores)[0]
    with monkeypatch.context() as m:
        for owner, name in ((F, "cross_entropy"), (F, "log_softmax"), (torch, "log_softmax"), (torch, "logsumexp"),
                            (torch.Tensor, "log_softmax"), (torch.Tensor, "logsumexp"), (F, "nll_loss")):
            m.setattr(owner, name, forbidden)
        before = scores.detach().clone()
        loss = SoftmaxLoss.apply(scores, y)
        assert loss.shape == () and loss.item() == pytest.approx(want.item(), abs=1e-12)
        (7 * loss).backward(retain_graph=True)
        assert same(scores.grad, 7 * grad)
        for owner in (torch, torch.Tensor, F):
            for name in ("exp", "softmax", "sigmoid"):
                if hasattr(owner, name):
                    m.setattr(owner, name, lambda *a, **k: pytest.fail("backward needs no new exponential"))
        (7 * loss).backward()
        assert same(scores.grad, 14 * grad), "a second backward must give the same"
    with monkeypatch.context() as m:
        assert torch.equal(before, scores.detach())
        assert torch.autograd.gradcheck(lambda s: SoftmaxLoss.apply(s, y), (scores,))
        big = torch.tensor([[1000.0, 0.0], [-1000.0, 0.0]], requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loss = SoftmaxLoss.apply(big, torch.tensor([0, 0]))
            loss.backward()
        assert loss.item() == pytest.approx(500) and big.grad.tolist() == [[0, 0], [-0.5, 0.5]]
        assert torch.autograd.graph.Node and type(SoftmaxLoss.apply(scores, y).grad_fn).__name__ == "SoftmaxLossBackward"


# ---------------------------------------------------------------- challenge
def test_challenge13():
    from challenge13 import Dropout, Linear, Module, Momentum

    used = names_used(inspect.getsource(inspect.getmodule(Module)))
    assert not [n for n in used if n.startswith(("torch.nn", "torch.optim"))], "write it yourself"

    class Block(Module):
        def __init__(self) -> None:
            self.inner = Linear(6, 6)
            self.drop = Dropout(0.5)

        def forward(self, x):
            return x + self.drop(torch.tanh(self.inner(x)))

    class Net(Module):
        def __init__(self) -> None:
            self.first = Linear(3, 6)
            self.blocks = [Block(), Block(), Block()]
            self.scale = torch.ones(6, requires_grad=True)
            self.shift = torch.ones(6)  # a fixed number, not trained
            self.last = Linear(6, 2)
            self.again = self.first  # a second use of the same layer
            self.pair = (Linear(6, 6), "text")

        def forward(self, x):
            h = self.first(x)
            for block in self.blocks:
                h = block(h)
            return self.last(self.pair[0](h * self.scale + self.shift))

    torch.manual_seed(6)
    net = Net()
    names = list(net.named())
    assert names == ["first.weight", "first.bias", "blocks.0.inner.weight", "blocks.0.inner.bias", "blocks.1.inner.weight",
                     "blocks.1.inner.bias", "blocks.2.inner.weight", "blocks.2.inner.bias", "scale", "last.weight", "last.bias",
                     "pair.0.weight", "pair.0.bias"]
    assert net.named()["blocks.1.inner.bias"] is net.blocks[1].inner.bias
    wide = Linear(400, 300)
    assert wide.weight.shape == (300, 400) and wide.weight.std().item() == pytest.approx(0.05, rel=0.05)
    assert wide.weight.is_leaf and wide.bias.abs().max() == 0

    x = torch.randn(64, 3)
    y = (x[:, 0] * x[:, 1] > 0).long()
    assert not torch.equal(net(x), net(x))
    assert net.train(False) is net and torch.equal(net(x), net(x)) and not net.blocks[2].drop.training
    net.train()
    assert net.blocks[2].drop.training and net.training
    drop, ones = Dropout(0.25), torch.ones(200, 200)
    out = drop(ones)
    assert out.unique().tolist() == [0.0, pytest.approx(4 / 3)] and out.mean().item() == pytest.approx(1, abs=0.02)

    net.train(False)
    tensors = list(net.named().values())
    unused = torch.ones(2, requires_grad=True)
    twins = [t.detach().clone().requires_grad_() for t in tensors]
    ours, theirs = Momentum([*tensors, unused], 0.05, 0.8), torch.optim.SGD(twins, lr=0.05, momentum=0.8)
    first = None
    for _ in range(60):
        ours.zero_grad()
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        for t, twin in zip(tensors, twins):
            twin.grad = t.grad.clone()
        ours.step()
        theirs.step()
        first = first or loss.item()
        assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(tensors, twins))
    assert loss.item() < 0.8 * first and unused.tolist() == [1, 1] and math.isfinite(loss.item())
    assert all(a is b for a, b in zip(tensors, net.named().values())), "update the tensors in place"

    class Tied(Module):
        def __init__(self) -> None:
            self.a, self.b = Linear(4, 4), Linear(4, 4)
            self.b.weight = self.a.weight

    assert list(Tied().named()) == ["a.weight", "a.bias", "b.bias"], "one tensor in two layers"
    t = torch.zeros(1, requires_grad=True)
    descent = Momentum([t], 1.0, 0.5)
    t.grad = torch.ones(1)
    descent.step()
    descent.zero_grad()
    descent.step()
    assert t.item() == -1, "no gradient, no step"
