"""Tests for chapter 16. They need PyTorch, and no GPU."""
import inspect
import itertools
import math
import random
import re
import sys
import time

import numpy as np
import pytest
from used import names_used

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402


# ---------------------------------------------------------------- 16.2
def test_ex2_view():
    from ex2_view import view

    assert view([]) == (1, 1) and view([(3, 1, 1)]) == (3, 1) and view([(1, 5, 1)]) == (1, 1)
    assert view([(3, 1, 1)] * 4) == (9, 1), "each layer adds 2"
    assert view([(2, 1, 1), (2, 2, 1), (2, 4, 1), (2, 8, 1)]) == (16, 1), "growing gaps"
    rng = random.Random(0)
    for _ in range(300):            # count the places that one output sees
        layers = [(rng.randint(1, 4), rng.randint(1, 3), rng.randint(1, 3)) for _ in range(rng.randint(1, 4))]
        ends = []
        for output in (0, 1):
            seen = {output}
            for kernel, gap, stride in reversed(layers):
                seen = {i * stride + k * gap for i in seen for k in range(kernel)}
            ends.append((min(seen), max(seen)))
        assert view(layers) == (ends[0][1] - ends[0][0] + 1, ends[1][0] - ends[0][0]), layers


def in_few_lines(function, *inputs):
    """Call it, but stop an endless loop."""
    lines = itertools.count()

    def watch(frame, event, arg):
        assert next(lines) < 10_000, f"{inputs}: this loop never ends"
        return watch

    before = sys.gettrace()
    sys.settrace(watch)
    try:
        return function(*inputs)
    finally:
        sys.settrace(before)


def test_ex2_one_place_forever():
    from ex2_view import layers_needed

    assert in_few_lines(layers_needed, 1, 1) == 0
    for places in (2, 100):
        with pytest.raises(ValueError):
            in_few_lines(layers_needed, places, 1)


def test_ex2_layers():
    from ex2_view import layers_needed, view

    assert layers_needed(1, 2) == 0 and layers_needed(16, 2) == 4 and layers_needed(17, 2) == 5 and layers_needed(3**12, 3) == 12
    assert layers_needed(3**12 + 1, 3) == 13
    assert layers_needed(125, 5) == 3 and layers_needed(216, 6) == 3, "a logarithm with decimals is not exact"
    for places, kernel in itertools.product(range(1, 60), (2, 3, 5)):
        n = layers_needed(places, kernel)
        sizes = [view([(kernel, kernel**i, 1) for i in range(m)])[0] for m in (n, max(n - 1, 0))]
        assert sizes[0] >= places and (n == 0 or sizes[1] < places)


# ---------------------------------------------------------------- 16.3
def small_net(rng, n=3, places=5, inputs=2, width=4):
    p = {"U": rng.normal(size=(inputs, width)), "W": rng.normal(size=(width, width)), "b": rng.normal(size=width)}
    return rng.normal(size=(n, places, inputs)), p


def test_ex3_forward():
    from ex3_through_time import forward

    x, p = small_net(np.random.default_rng(0))
    net = nn.RNN(2, 4, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        net.weight_ih_l0[:], net.weight_hh_l0[:] = torch.tensor(p["U"].T), torch.tensor(p["W"].T)
        net.bias_ih_l0[:], net.bias_hh_l0[:] = torch.tensor(p["b"]), 0.0
        want = net(torch.tensor(x))[0].numpy()
    assert np.allclose(forward(x, p), want)


@pytest.mark.parametrize("places", [1, 5])
def test_ex3_backward(places):
    from ex3_through_time import backward, forward

    rng = np.random.default_rng(places)
    x, p = small_net(rng, places=places)
    dh = rng.normal(size=(3, places, 4)) * (rng.random((1, places, 1)) < 0.7)      # some states are not used by the loss
    dh[:, -1] = rng.normal(size=(3, 4))
    keep = [x.copy(), dh.copy(), {k: v.copy() for k, v in p.items()}]
    grads, dx = backward(x, forward(x, p), dh, p)
    assert np.array_equal(x, keep[0]) and np.array_equal(dh, keep[1]) and all(np.array_equal(p[k], keep[2][k]) for k in p), "the inputs stay"
    assert set(grads) == {"U", "W", "b"}

    def value():
        return (forward(x, p) * dh).sum()

    for name, array, got in [("x", x, dx), *((k, p[k], grads[k]) for k in p)]:
        assert got.shape == array.shape, name
        for i in np.ndindex(array.shape):
            old = array[i]
            array[i] = old + 1e-5
            up = value()
            array[i] = old - 1e-5
            down = value()
            array[i] = old
            assert abs((up - down) / 2e-5 - got[i]) < 1e-6, (name, i)


# ---------------------------------------------------------------- 16.4
def test_ex4_gates():
    from ex4_gates import gru

    torch.manual_seed(0)
    net = nn.GRU(3, 5, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        net.bias_hh_l0[:] = 0.0
    p = {}
    for i, gate in enumerate("rzn"):       # PyTorch keeps the three parts in one matrix, in this order
        part = slice(5 * i, 5 * i + 5)
        p[f"U_{gate}"], p[f"W_{gate}"], p[f"b_{gate}"] = net.weight_ih_l0[part].T, net.weight_hh_l0[part].T, net.bias_ih_l0[part]
    p = {k: v.detach().clone().requires_grad_() for k, v in p.items()}
    x, lengths = torch.randn(6, 7, 3, dtype=torch.float64), torch.tensor([7, 1, 4, 0, 6, 7])
    want = torch.stack([net(x[i:i + 1, :n])[0][0, -1] if n else torch.zeros(5, dtype=torch.float64) for i, n in enumerate(lengths.tolist())])
    assert torch.allclose(gru(x, lengths, p), want), "the state at the row's own end"
    dirty = x.clone()
    for i, n in enumerate(lengths.tolist()):
        dirty[i, n:] = math.nan
    got = gru(dirty, lengths, p)
    assert torch.allclose(got, want), "what stands after the end must not matter"
    broken = dirty.clone()
    broken[0, 2, 1] = math.nan
    assert gru(broken, lengths, p)[0].isnan().any(), "a nan inside a row is a real error, do not hide it"
    pull = torch.randn_like(want)
    grads = torch.autograd.grad((got * pull).sum(), list(p.values()))
    net_grads = torch.autograd.grad((want * pull).sum(), [net.weight_ih_l0, net.weight_hh_l0, net.bias_ih_l0])
    for (name, _), g in zip(p.items(), grads):
        whole = net_grads["UWb".index(name[0])]
        part = whole[5 * "rzn".index(name[2]):][:5]
        assert torch.allclose(g, part.T if part.ndim == 2 else part), f"the gradient of {name}, also with nan after the end"


# ---------------------------------------------------------------- 16.5
def slow_group_loss(v, group, temperature):
    v = [[a / math.sqrt(sum(b * b for b in row)) for a in row] for row in v.tolist()]
    losses = []
    for i in range(len(v)):
        others = [j for j in range(len(v)) if j != i]
        partners = [j for j in others if group[j] == group[i]]
        if partners:
            s = {j: sum(a * b for a, b in zip(v[i], v[j])) / temperature for j in others}
            top = max(s.values())
            total = top + math.log(sum(math.exp(a - top) for a in s.values()))
            losses.append(sum(total - s[j] for j in partners) / len(partners))
    return sum(losses) / len(losses) if losses else 0.0


def test_ex5_group_loss():
    from ex5_group_loss import group_loss

    torch.manual_seed(0)
    v = torch.randn(9, 4, dtype=torch.float64) * torch.rand(9, 1, dtype=torch.float64) * 5
    for group in ([0, 0, 1, 1, 1, 2, 3, 3, 0], [7] * 9, [0, 1, 2, 3, 4, 5, 6, 7, 7]):
        for temperature in (0.05, 0.5, 2.0):
            got = group_loss(v, torch.tensor(group), temperature).item()
            assert got == pytest.approx(slow_group_loss(v, group, temperature)), (group, temperature)
    w = v.float().requires_grad_()
    sharp = group_loss(w, torch.tensor([0, 0, 1, 1, 1, 2, 3, 3, 0]), 0.001)
    assert sharp.item() == pytest.approx(slow_group_loss(v, [0, 0, 1, 1, 1, 2, 3, 3, 0], 0.001), rel=1e-3), "a small temperature"
    sharp.backward()
    assert w.grad.isfinite().all() and w.grad.any()
    mixed = torch.tensor([0, 0, 1, 1, 1, 2, 3, 3, 0])
    assert torch.autograd.gradcheck(lambda u: group_loss(u, mixed, 0.5), v.requires_grad_()), "the gradient"


def test_ex5_only_the_direction_counts():
    from ex5_group_loss import group_loss

    v, group = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]), torch.tensor([0, 0, 1])
    w = torch.randn(6, 5, generator=torch.Generator().manual_seed(1))
    for size in (1e-30, 1e-14, 1.0, 1e25):
        assert group_loss(v * size, group, 1.0).item() == pytest.approx(math.log(1 + math.exp(-2)), rel=1e-5), size
        u = (w * size).requires_grad_()
        loss = group_loss(u, torch.tensor([0, 1, 0, 1, 2, 2]), 0.5)
        assert loss.item() == pytest.approx(group_loss(w, torch.tensor([0, 1, 0, 1, 2, 2]), 0.5).item(), rel=1e-4), size
        loss.backward()
        assert u.grad.isfinite().all()


def test_ex5_nobody_has_a_partner():
    from ex5_group_loss import group_loss

    for n in (1, 4):
        v = torch.randn(n, 3, requires_grad=True)
        loss = group_loss(v, torch.arange(n), 0.1)
        loss.backward()
        assert loss.item() == 0 and not v.grad.any()


# ---------------------------------------------------------------- 16.6
def test_ex6_forward():
    from ex6_repair import Matcher

    torch.manual_seed(0)
    model = Matcher(9).eval()
    x = torch.randint(1, 9, (5, 6))
    x[2, 3:] = x[4, 1:] = 0
    out = model(x)
    assert torch.allclose(out.norm(dim=1), torch.ones(5)), "each row has length 1"
    assert torch.allclose(model(F.pad(x, (0, 7))), out, atol=1e-6), "zeros at the end change nothing"
    assert torch.allclose(torch.cat([model(row[None]) for row in x]), out, atol=1e-6), "each row alone gives the same"


def test_ex6_loss():
    from ex6_repair import loss

    class Given(nn.Module):
        def forward(self, x):
            return x

    a = F.normalize(torch.randn(6, 4, generator=torch.Generator().manual_seed(1)), dim=1)
    b = F.normalize(torch.randn(6, 4, generator=torch.Generator().manual_seed(2)), dim=1)
    scores, right = a @ b.T / 0.2, torch.arange(6)
    want = (F.cross_entropy(scores, right) + F.cross_entropy(scores.T, right)) / 2
    assert loss(Given(), a, b, 0.2).item() == pytest.approx(want.item())
    assert loss(Given(), a, b, 0.2).item() == pytest.approx(loss(Given(), b, a, 0.2).item()), "both directions"


def test_ex6_found():
    from ex6_repair import found

    class Given(nn.Module):
        def forward(self, x):
            return x

    angles = torch.tensor([0.0, 0.1, 1.0, 1.15, 3.0])
    v = torch.stack([angles.cos(), angles.sin()], 1)
    assert found(Given(), v, torch.tensor([0, 1, 0, 1, 2])) == 0.0, "a row must not find itself"
    assert found(Given(), v, torch.tensor([0, 1, 0, 1, 2]), k=2) == 0.5 and found(Given(), v, torch.tensor([0, 1, 0, 1, 2]), k=3) == 1.0
    assert found(Given(), v, torch.tensor([0, 0, 1, 2, 3])) == 1.0, "a row without a partner does not count"
    twice = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    assert found(Given(), twice, torch.tensor([0, 1, 1, 0])) == 0.0, "two equal rows: the other one is found, not the row itself"


def test_ex6_learns():
    from ex6_repair import Matcher, found, loss

    torch.manual_seed(0)
    words = torch.randint(1, 9, (300, 8))

    def spelled(rows):
        out = words[rows].clone()
        out[torch.arange(len(rows)), torch.randint(8, (len(rows),))] = torch.randint(1, 9, (len(rows),))
        return out

    model = Matcher(9)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        rows = torch.randperm(200)[:64]
        step = loss(model, spelled(rows), spelled(rows))
        optimizer.zero_grad()
        step.backward()
        optimizer.step()
    new = torch.arange(200, 300).repeat(2)
    assert found(model, spelled(new), new) > 0.6


# ---------------------------------------------------------------- 16.8
@pytest.mark.parametrize("gaps, kernel", [((1, 2, 4), 2), ((1, 3), 3), ((2, 1), 3), ((1, 1), 1)])
def test_ex8_same_scores(gaps, kernel):
    from ex8_stream import Stream
    from sequences import Tree

    torch.manual_seed(0)
    tree = Tree(gaps, width=16, kernel=kernel).eval()
    x = torch.randint(27, (3, 25))
    with torch.no_grad():
        want = tree(x)
    stream, other = Stream(tree, 3), Stream(tree, 1)
    for t in range(25):
        assert torch.allclose(stream.next(x[:, t]), want[:, t], atol=1e-5), f"place {t}"
        assert torch.allclose(other.next(x[1:2, t]), want[1:2, t], atol=1e-5), "two streams do not disturb each other"


def test_ex8_work_does_not_grow():
    from ex8_stream import Stream
    from sequences import Tree

    tree = Tree((1, 2, 4), width=16).eval()
    rows = []
    for conv in tree.convs:
        conv.layer.register_forward_hook(lambda m, inputs, out: rows.append(inputs[0].reshape(-1, inputs[0].shape[-1]).shape[0]))
    stream = Stream(tree, 2)
    for t in range(40):
        stream.next(torch.tensor([1, 2]))
    assert sum(rows) == 40 * 3 * 2, "one place, one use of each layer"


# ---------------------------------------------------------------- challenge
def signals(count, first_half, seed):
    rng = torch.Generator().manual_seed(seed)
    shape = 1.6 * torch.randn(4, 7, 3, generator=torch.Generator().manual_seed(77)).sign()
    x, y = torch.randn(count, 64, 3, generator=rng), torch.randint(4, (count,), generator=rng)
    start = torch.randint(26, (count,), generator=rng) + (0 if first_half else 32)
    for i in range(count):
        x[i, start[i]:start[i] + 7] += shape[y[i]]
    return x, y


def test_challenge():
    import challenge16

    forbidden = re.compile(r"torch\b.*(Conv|RNN|GRU|LSTM|Transformer|\.conv|\.gru|\.lstm|\.rnn)|.*\.(roll|flip|fliplr)$")
    found = sorted(filter(forbidden.match, names_used(inspect.getsource(challenge16))))
    assert not found, f"not allowed: {found}"
    x, y = signals(2000, True, 0)
    keep = x.clone()
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    start = time.perf_counter()
    model = challenge16.train(x, y)
    took = time.perf_counter() - start
    torch.set_num_threads(before)
    assert took < 60, f"{took:.0f} seconds"
    assert torch.equal(x, keep)
    assert sum(p.numel() for p in model.parameters()) <= 20_000, "at most 20,000 weights"
    model.eval()
    with torch.no_grad():
        for first_half in (True, False):
            u, v = signals(2000, first_half, 1)
            right = (model(u).argmax(1) == v).float().mean().item()
            assert right > 0.95, f"{right:.1%} right when the signal is in the {'first' if first_half else 'second'} half"
