"""Tests for the code of chapter 15. CPU only."""
import math

import pytest

torch = pytest.importorskip("torch")
from checks15 import (CHECKS, examine, follows_the_plan, learns_by_heart, lowest_loss, reads_real_text,  # noqa: E402
                      starts_at_guessing, treats_each_alone)
from places import split_names  # noqa: E402
from plants import PLANTS, GapAndMixed, LastLayer, LastLayerTooLarge  # noqa: E402
from program import Program  # noqa: E402

NAMES = split_names()[0][:3000]
FINDS = {"gap in the context": "reads_real_text", "target in the context": "reads_real_text", "rows drawn twice": "reads_real_text",
         "softmax twice": "learns_by_heart", "mixed examples": "treats_each_alone", "frozen table": "moves_every_weight",
         "gradients pile up": "learns_by_heart", "rate falls twice as fast": "follows_the_plan", "dropout in use": "measures_the_same_twice"}


@pytest.fixture(autouse=True)
def two_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_the_healthy_program_learns():
    program = Program(NAMES, steps=150)
    losses = [program.step(*program.batch(256)) for _ in range(150)]
    assert losses[0] == pytest.approx(math.log(28), abs=0.05) and sum(losses[-10:]) / 10 < 2.3
    assert program.evaluate(NAMES[:200]) == program.evaluate(NAMES[:200]) < 2.3


@pytest.mark.parametrize("name", [n for n in PLANTS if n != "rate times ten"])
def test_each_check_finds_its_error_and_no_other(name):
    def make(names, steps=2000):
        return PLANTS[name](names, steps, 0)

    found = {check.__name__ for check in CHECKS if check is not learns_by_heart and check(make, NAMES)}
    if FINDS.get(name) == "learns_by_heart" or name in ("healthy", "mixed examples"):
        found |= {"learns_by_heart"} if learns_by_heart(make, NAMES) else set()
    assert found == ({FINDS[name]} if name in FINDS else set())


def test_a_large_rate_passes_all_checks():
    assert examine(lambda names, steps=2000: PLANTS["rate times ten"](names, steps, 0), NAMES) == {}


def test_lowest_loss():
    x, y = torch.tensor([[1, 2], [1, 2], [1, 2], [3, 3]]), torch.tensor([5, 5, 6, 7])
    assert lowest_loss(x, y) == pytest.approx(-(2 * math.log(2 / 3) + math.log(1 / 3)) / 4)
    assert lowest_loss(x[2:], y[2:]) == 0


def test_the_plan_is_used_once():
    program = Program(NAMES, steps=40)
    rates = []
    for _ in range(40):
        rates.append(program.optimizer.param_groups[0]["lr"])
        program.step(*program.batch(8))
    assert rates[0] == 2e-3 and rates == sorted(rates, reverse=True) and program.optimizer.param_groups[0]["lr"] < 1e-9
    assert follows_the_plan(Program, NAMES) is None


def test_the_start_of_the_last_layer():
    """PyTorch's own start is healthy. A start 100 times larger than ours is not."""
    for seed in range(5):
        assert starts_at_guessing(lambda names, steps=2000: LastLayer(names, steps, seed), NAMES) is None
        assert starts_at_guessing(lambda names, steps=2000: LastLayerTooLarge(names, steps, seed), NAMES)


def test_two_errors_and_one_repair():
    """The repair of the gap turns its own check green, and leaves the other one red."""
    both, repaired = GapAndMixed, PLANTS["mixed examples"]
    assert reads_real_text(both, NAMES) and treats_each_alone(both, NAMES)
    assert reads_real_text(repaired, NAMES) is None and treats_each_alone(repaired, NAMES)
