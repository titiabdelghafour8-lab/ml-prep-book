"""Tests for the code of chapter 16. CPU only."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from apart import Window  # noqa: E402
from collect import collect  # noqa: E402
from encoder import END, Encoder, Pairs, codes, contrast, train_encoder, vectors  # noqa: E402
from memory import Reader, first_letter, way_back  # noqa: E402
from moves import last_over_first  # noqa: E402
from places import examples, split_names  # noqa: E402
from rules import likenesses, sound  # noqa: E402
from sequences import CausalConv, Recurrent, Tree, as_rows, name_loss, train  # noqa: E402
from spellings import edit_likeness, flat, group_numbers, groups, hits, interval, piece_vectors, read_places, split_groups, table  # noqa: E402


@pytest.fixture(autouse=True)
def two_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_rows_hold_the_same_examples_as_before():
    names = split_names()[1][:200]
    x, y = as_rows(names)
    assert (y >= 0).sum().item() == sum(len(name) + 1 for name in names) == len(examples(names, 8)[1])
    assert x[0, 0] == 0 and torch.equal(x[0, 1:len(names[0]) + 1], y[0, :len(names[0])]) and y[0, len(names[0])] == 0


@pytest.mark.parametrize("make", [lambda: Tree(width=16), lambda: Tree((1, 3), 16, kernel=3), lambda: Recurrent("gru", 16), lambda: Recurrent("tanh", 16),
                                  lambda: Window(True, 16), lambda: Window(False, 16)])
def test_no_model_looks_ahead(make):
    torch.manual_seed(0)
    model, x = make().eval(), torch.randint(28, (2, 19)) % 27
    for place in (1, 7, 18):
        other = x.clone()
        other[:, place:] = (other[:, place:] + 1) % 27
        assert torch.allclose(model(x)[:, :place], model(other)[:, :place], atol=1e-6)
        assert not torch.allclose(model(x)[:, place], model(other)[:, place], atol=1e-4), "and it uses its own place"


def test_the_tree_sees_sixteen_places():
    torch.manual_seed(0)
    tree, x = Tree(width=32).eval(), torch.randint(1, 27, (1, 19))
    now = tree(x)[0, 18]
    for back in range(19):
        other = x.clone()
        other[0, 18 - back] = other[0, 18 - back] % 26 + 1
        assert torch.equal(tree(other)[0, 18], now) == (back >= 16), back


def test_causal_conv_is_the_layer_of_pytorch():
    ours, theirs = CausalConv(5, 7, 3, 2), nn.Conv1d(5, 7, 3, dilation=2)
    with torch.no_grad():
        theirs.weight[:] = ours.layer.weight.view(7, 3, 5).transpose(1, 2)
        theirs.bias[:] = ours.layer.bias
        h = torch.randn(2, 11, 5)
        assert torch.allclose(ours(h), theirs(F.pad(h.transpose(1, 2), (4, 0))).transpose(1, 2), atol=1e-6)


def test_shared_weights_are_the_same_everywhere():
    shared, apart = Window(True, 20).eval(), Window(False, 20).eval()
    with torch.no_grad():
        apart.look.weight[:] = shared.look.weight
        for name in ("w1", "b1", "w2", "b2"):
            getattr(apart, name)[:] = getattr(shared, name)
    x = torch.randint(27, (4, 19))
    assert torch.allclose(shared(x), apart(x), atol=1e-6)


def test_it_learns_and_ignores_the_end():
    x, y = as_rows(split_names()[0][:2000])
    torch.manual_seed(0)
    model = train(Tree(width=32), x, y, steps=150)
    with torch.no_grad():
        assert name_loss(model, x, y).item() < 2.4
        assert name_loss(model, x, y).item() == pytest.approx(name_loss(model, F.pad(x, (0, 3)), F.pad(y, (0, 3), value=-1)).item(), abs=1e-5)


def test_the_gradient_through_time():
    x = torch.randn(32, 31, 32)
    torch.manual_seed(0)
    size = {(kind, start): way_back(Reader(kind, start).net, x) for kind in ("tanh", "gru") for start in ("usual", "better")}
    assert all(size[kind, "usual"][0] < 1e-6 < 1e-3 < size[kind, "better"][0] for kind in ("tanh", "gru"))
    rows, answer = first_letter(50, 9, torch.Generator().manual_seed(0))
    assert torch.equal(rows[:, 0], answer) and rows.min() >= 1 and rows.max() <= 8
    assert len(Reader("tree", places=80).convs) == 7


def test_the_moves_of_the_tree():
    """129 places need one move, 64 places need six: the length is not what counts."""
    size = {(n, start): last_over_first(n, start, 0) for n in (32, 64, 129) for start in ("usual", "better")}
    assert size[129, "usual"] < 10 < 300 < size[32, "usual"] < size[64, "usual"]
    assert all(size[n, "better"] < size[n, "usual"] for n in (32, 64, 129))


def test_the_rules():
    assert sound("ouarzazate") == sound("warzazat") == "wrzzt" and sound("qsar") == sound("ksar") and sound("aeo") == "-"
    found = likenesses(["ouarzazate", "warzazat", "ouezzane"], ["agadir", "fes"])
    assert found["with rules"][0, 1] > found["with rules"][0, 2] and set(found) == {"edit distance", "pieces", "edit and pieces", "with rules"}


def test_blocks_leave_out_the_others():
    torch.manual_seed(0)
    places = [[f"{a}{b}a", f"{a}{b}e"] for a in "bcdfghklm" for b in "aeiou"]
    model = train_encoder(places, steps=1, batch=8, block=1, model=Encoder(width=16, size=8))
    assert model.last_loss == 0.0, "nobody competes, so there is no loss"


def test_groups_share_nothing():
    small = groups([["a", "b"], ["c", "d"], ["b", "e"], ["x", "y"], ["e", "f"]])
    assert sorted(len(g) for g in small) == [1, 1, 3]
    parts = split_groups()
    words = [{s for place in flat(part) for s in place} for part in parts]
    assert not words[0] & words[1] and not words[0] & words[2] and not words[1] & words[2]
    assert sum(len(flat(part)) for part in parts) == len(read_places()) == 11213


def test_the_searches():
    spellings, right = table([["ouarzazate", "warzazat"], ["fes", "fas", "fez"], ["rabat", "ribat"]])
    assert right.sum() == 2 + 6 + 2 and not right.diagonal().any()
    e = edit_likeness(spellings)
    i, j = spellings.index("fes"), spellings.index("fez")
    assert e[i, j] == pytest.approx(2 / 3) and np.allclose(e, e.T) and hits(e, right).mean() == 1.0
    v = piece_vectors(spellings, spellings)
    assert np.allclose((v * v).sum(1), 1) and hits(v @ v.T, right).mean() > 0.5
    low, high = interval(np.array([1, 1, 0, 0, 1.0]), np.array([0, 0, 1, 1, 2]))
    assert 0 <= low < 0.6 < high <= 1
    assert group_numbers([[["a", "b"]], [["c", "d"], ["d", "e"]]], ["a", "d", "e"]).tolist() == [0, 1, 1]


def test_the_encoder_does_not_see_the_filling():
    torch.manual_seed(0)
    model = Encoder(width=16, size=8).eval()
    x = codes(["fes", "ait ourir"])
    assert torch.allclose(model(x), model(F.pad(x, (0, 5), value=END)), atol=1e-6)
    assert torch.allclose(model(x)[:1], model(x[:1, :5]), atol=1e-6)


def test_contrast():
    v = F.normalize(torch.randn(5, 4), dim=1)
    nobody = torch.zeros(5, 5, dtype=torch.bool)
    equal = torch.ones(5, 4) / 2
    assert contrast(equal, equal, 0.1, nobody).item() == pytest.approx(np.log(5)), "all equal: guessing"
    assert contrast(v, v, 0.01, nobody).item() < 0.05
    left_out = nobody.clone()
    left_out[0, 1] = left_out[1, 0] = True
    assert contrast(v, v, 1.0, left_out) < contrast(v, v, 1.0, nobody)


def test_pairs():
    places = [["aaa", "bbb"], ["ccc", "ddd", "eee"], ["bbb", "fff"]]
    pairs, word = Pairs(places, "cpu", 0), {}
    for s in {s for place in places for s in place}:
        word[tuple(codes([s])[0].tolist())] = s
    seen = set()
    for _ in range(30):
        a, b, same = pairs.batch(6)
        a, b = ([word[tuple(row.tolist())] for row in part] for part in (a, b))
        for i in range(6):
            assert a[i] != b[i] and any(a[i] in place and b[i] in place for place in places) and not same[i, i]
            seen.add((a[i], b[i]))
            for j in range(6):
                if i != j and any({a[i], b[i]} <= set(p) and {a[j], b[j]} <= set(p) for p in places):
                    assert same[i, j], "another spelling of the same place is no wrong answer"
    assert len(seen) == 2 + 6 + 2, "all pairs, in both directions"


def test_the_encoder_learns():
    places = flat(split_groups()[0])[:600]
    spellings, right = table(flat(split_groups()[1])[:200])
    torch.manual_seed(0)
    before = vectors(Encoder(width=64, size=32).eval(), spellings)
    after = vectors(train_encoder(places, steps=150, batch=64, model=Encoder(width=64, size=32)), spellings)
    assert hits(after @ after.T, right).mean() > hits(before @ before.T, right).mean() + 0.05


def test_collect_continues(tmp_path):
    file = tmp_path / "runs.csv"
    collect(dict, [{"n": 3}], file, ["n", "result"], workers=1)
    file.write_text("n,result\n3,old\n4,gone\n")
    collect(dict, [{"n": 1}, {"n": 3}], file, ["n", "result"], workers=1)
    assert file.read_text().split() == ["n,result", "1,", "3,old"], "a finished row is not computed again"
