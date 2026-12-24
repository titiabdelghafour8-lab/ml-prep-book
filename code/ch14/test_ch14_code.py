"""Tests for the code of chapter 14. No GPU needed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from checkpoint import Run  # noqa: E402
from deepmodel import DeepModel  # noqa: E402
from inside import look_inside  # noqa: E402
from machines import MACHINES, readings  # noqa: E402
from signalsize import predicted_sizes, way_back_factor  # noqa: E402


@pytest.fixture(scope="module")
def data() -> tuple[torch.Tensor, torch.Tensor]:
    draw = torch.Generator().manual_seed(0)
    return torch.randint(28, (2000, 8), generator=draw), torch.randint(28, (2000,), generator=draw)


@pytest.mark.parametrize("gain", [3**-0.5, 1.0, 5 / 3])
def test_theory_and_network_agree(data, gain) -> None:
    torch.manual_seed(0)
    model = DeepModel(5, hidden=1000, gain=gain)
    torch.nn.init.normal_(model.look.weight)
    ratio = np.array(look_inside(model, *data).signal) / predicted_sizes(gain, 5)
    assert np.abs(ratio - 1).max() < 0.08


def test_way_back() -> None:
    assert way_back_factor(1.0, 1e-6) == pytest.approx(1) and way_back_factor(0.5, 1e-6) == pytest.approx(0.5)
    x = np.random.default_rng(0).normal(size=1_000_000) * 0.65 * 5 / 3
    assert way_back_factor(5 / 3, 0.65) == pytest.approx(5 / 3 * np.sqrt(((1 - np.tanh(x) ** 2) ** 2).mean()), rel=0.005)


def test_pytorchs_own_start_has_gain_one_over_root_three() -> None:
    torch.manual_seed(0)
    assert torch.nn.Linear(1000, 1000).weight.std().item() * 1000**0.5 == pytest.approx(3**-0.5, rel=0.01)


def test_looking_changes_nothing(data) -> None:
    def trained(look: bool) -> dict[str, torch.Tensor]:
        torch.manual_seed(0)
        run = Run(DeepModel(3, hidden=30, norm="batch", shortcut=True, drop=0.2), 12)
        for _ in range(4):
            run.train(*data, 3, batch=64)
            if look:
                look_inside(run.model, *data)
        assert not any(b._forward_hooks or b.tanh._forward_hooks for b in run.model.blocks)
        return run.model.state_dict()

    assert all(torch.equal(a, b) for a, b in zip(trained(False).values(), trained(True).values()))


@pytest.mark.parametrize("norm, shortcut", [("none", False), ("batch", False), ("layer", False), ("none", True), ("layer", True)])
def test_the_numbers_are_those_of_the_real_signal(data, norm, shortcut) -> None:
    torch.manual_seed(0)
    model = DeepModel(4, hidden=30, norm=norm, shortcut=shortcut)
    look = look_inside(model, *data)
    h, sizes, flat = model.look(data[0]).flatten(1), [], []
    for i, b in enumerate(model.blocks):
        if shortcut and i:
            new = torch.tanh(b.layer(b.norm(h)))
            h = h + new
        else:
            h = new = torch.tanh(b.norm(b.layer(h)))
        sizes.append(h.square().mean().sqrt().item())
        flat.append((new.abs() > 0.97).float().mean().item())
    assert look.signal == pytest.approx(sizes, rel=1e-5) and look.flat == pytest.approx(flat, abs=1e-6)
    F.cross_entropy(model.last(h), data[1]).backward()
    assert look.gradient == pytest.approx([b.layer.weight.grad.square().mean().sqrt().item() for b in model.blocks], rel=1e-4)


@pytest.mark.parametrize("norm", ["batch", "layer"])
def test_a_stopped_run_continues_exactly(data, norm, tmp_path) -> None:
    def new() -> Run:
        torch.manual_seed(1)
        return Run(DeepModel(3, hidden=40, norm=norm, shortcut=True, drop=0.2), 40)

    whole = new()
    whole.train(*data, 40, batch=64)
    first = new()
    first.train(*data, 17, batch=64)
    first.save(tmp_path / "run.pt")
    torch.manual_seed(99)
    second = Run(DeepModel(3, hidden=40, norm=norm, shortcut=True, drop=0.2), 40, seed=5)
    second.load(tmp_path / "run.pt")
    second.train(*data, 23, batch=64)
    assert second.step == 40 and [f.name for f in tmp_path.iterdir()] == ["run.pt"]
    assert all(torch.equal(a, b) for a, b in zip(whole.model.state_dict().values(), second.model.state_dict().values()))


def test_machines() -> None:
    x, y, machine = readings(30, 0)
    assert x.shape == (30 * MACHINES, 8) and x.dtype == torch.float32 and y.dtype == torch.int64
    assert machine.tolist() == [m for m in range(MACHINES) for _ in range(30)] and 0.4 < y.float().mean() < 0.6
    level = x.reshape(MACHINES, 30, 8).mean(1)
    again = readings(30, 1)[0].reshape(MACHINES, 30, 8).mean(1)
    assert (level - again).abs().max() < 1.2 and level.std() > 2, "the machines keep their level"
