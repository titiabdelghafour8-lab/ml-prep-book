import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from checks13 import torch_gradients, train_together  # noqa: E402
from handmlp import backward, forward, losses, start  # noqa: E402
from livedata import FEATURES, LiveExamples  # noqa: E402
from places import examples, split_names  # noqa: E402
from torchlm import NameModel, adopt, fit, score  # noqa: E402


@pytest.fixture(scope="module")
def data() -> tuple:
    names, held, _ = split_names()
    return *examples(names, 8)[:2], *examples(held, 8)[:2]


def test_gradients_agree_with_the_hand_written_ones(data) -> None:
    x, y = data[0][:200], data[1][:200]
    rng = np.random.default_rng(0)
    p = {name: a + 0.1 * rng.normal(size=a.shape) for name, a in start().items()}
    ours, theirs = backward(p, forward(p, x), y), torch_gradients(p, x, y)
    assert ours.keys() == theirs.keys()
    assert all(np.abs(ours[k] - theirs[k]).max() < 1e-15 for k in ours)


def test_training_agrees_in_both_precisions(data) -> None:
    p = start()
    assert max(train_together(p, adopt(p), *data[:2], (1, 200))) < 1e-13
    p = start()
    gaps = train_together(p, adopt(p).float(), *data[:2], (1, 200))
    assert 1e-9 < gaps[0] < 1e-6 and gaps[1] < 1e-4


def test_model_and_score(data) -> None:
    torch.manual_seed(0)
    model = NameModel()
    v, w = torch.tensor(data[2][:5000]), torch.tensor(data[3][:5000])
    assert sum(p.numel() for p in model.parameters()) == 47_576
    first = score(model, v, w)
    assert first == pytest.approx(np.log(28), abs=0.1)
    assert first == pytest.approx(score(model, v, w, batch=999), abs=1e-6)
    assert model.training and first == pytest.approx(F.cross_entropy(model(v), w).item(), abs=1e-5)
    p = start()
    assert score(adopt(p), v, w) == pytest.approx(losses(p, data[2][:5000], data[3][:5000]).mean(), abs=1e-12)


def test_fit_learns_and_repeats(data) -> None:
    x, y, v, w = (torch.tensor(a) for a in data)
    results = []
    for _ in range(2):
        torch.manual_seed(0)
        model = NameModel(hidden=100)
        fit(model, x, y, steps=300)
        results.append(score(model, v, w))
    assert results[0] == results[1] < 2.3


def test_live_examples() -> None:
    data = LiveExamples(4000, 0)
    x, y = map(torch.stack, zip(*[(a, torch.tensor(b)) for a, b in (data[i] for i in range(4000))]))
    truth = (x[:, 0] + x[:, 1] > 0) == (x[:, 2] - x[:, 3] > 0)
    assert x.shape == (4000, FEATURES) and (truth.long() == y).float().mean().item() == pytest.approx(0.9, abs=0.02)
    assert not torch.equal(data[0][0], data[0][0])
