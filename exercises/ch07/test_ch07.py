import ast
import inspect
import time
import tracemalloc

import numpy as np
import pytest


def names_in(module) -> set[str]:
    tree = ast.walk(ast.parse(inspect.getsource(module)))
    return {str(getattr(n, "attr", getattr(n, "id", getattr(n, "module", getattr(n, "name", ""))))) for n in tree}


def spread(y: np.ndarray) -> float:
    return float(((y - y.mean()) ** 2).sum()) if len(y) else 0.0


# ---------------------------------------------------------------- 7.2
def gain_of(x, y, j, threshold, missing_left):
    """The gain of one split, and the size of its smaller side."""
    left = np.where(np.isnan(x[:, j]), missing_left, x[:, j] <= threshold)
    return spread(y) - spread(y[left]) - spread(y[~left]), min(left.sum(), (~left).sum())


def best_by_hand(x, y, min_leaf):
    best = 0.0
    for j in range(x.shape[1]):
        values = np.unique(x[~np.isnan(x[:, j]), j])
        for threshold in [*(values[1:] + values[:-1]) / 2, np.inf]:
            for missing_left in (False, True):
                gain, size = gain_of(x, y, j, threshold, missing_left)
                if size >= min_leaf:
                    best = max(best, gain)
    return best


@pytest.mark.parametrize("seed", range(12))
def test_ex2_finds_the_best_split(seed):
    from ex2_missing_split import best_split_missing

    rng = np.random.default_rng(seed)
    n, min_leaf = int(rng.integers(8, 30)), int(rng.integers(1, 5))
    x = rng.normal(size=(n, 4))
    x[:, 1] = rng.integers(0, 3, size=n)  # many equal values
    x[rng.random(x.shape) < [0.3, 0.3, 0.0, 0.8]] = np.nan
    y = rng.normal(size=n) + 100 + np.isnan(x[:, seed % 2]) * (seed % 3)
    x0, y0 = x.copy(), y.copy()
    gain, j, threshold, missing_left = best_split_missing(x, y, min_leaf)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(y, y0)
    assert gain == pytest.approx(best_by_hand(x, y, min_leaf))
    real, size = gain_of(x, y, j, threshold, missing_left)
    assert real == pytest.approx(gain) and size >= min_leaf, "the split does not have the gain you return"


def test_ex2_missing_is_a_clue():
    from ex2_missing_split import best_split_missing

    x = np.array([[1.0], [np.nan], [2.0], [np.nan], [3.0]])
    gain, j, threshold, missing_left = best_split_missing(x, np.array([0.0, 5.0, 0.0, 5.0, 0.0]))
    assert gain == pytest.approx(30.0) and (j, threshold, bool(missing_left)) == (0, np.inf, False)
    none, x = (0.0, -1, 0.0, False), np.arange(5.0)[:, None]
    for empty in (np.full((5, 1), np.nan), np.ones((5, 1))):
        assert best_split_missing(empty, np.arange(5.0)) == none
    assert best_split_missing(x, np.arange(5.0), min_leaf=3) == none
    assert best_split_missing(x, np.full(5, 3.0)) == none  # nothing to gain


def test_ex2_is_fast():
    from ex2_missing_split import best_split_missing

    rng = np.random.default_rng(0)
    x = rng.normal(size=(100_000, 5))
    x[rng.random(x.shape) < 0.2] = np.nan
    start = time.perf_counter()
    best_split_missing(x, rng.normal(size=100_000))
    assert time.perf_counter() - start < 3.0, "no loop over the rows"


# ---------------------------------------------------------------- 7.3
def test_ex3_one_split_by_hand():
    from ex3_leafwise import leafwise_tree

    codes = np.array([[0, 3], [1, 0], [2, 3], [3, 0]])
    g, h = np.array([-1.0, -1.0, 2.0, 1.0]), np.array([1.0, 1.0, 2.0, 1.0])
    # best split: feature 0 after bin 1. G = -2, H = 2 on the left, G = 3, H = 3 on the right
    out, new = leafwise_tree(codes, g, h, np.array([[1, 9], [2, 9], [7, 9]]), max_leaves=2, lam=1.0)
    np.testing.assert_allclose(out, [2 / 3, 2 / 3, -3 / 4, -3 / 4])
    np.testing.assert_allclose(new, [2 / 3, -3 / 4, -3 / 4])
    out, new = leafwise_tree(codes, g, h, codes, max_leaves=1, lam=1.0)
    np.testing.assert_allclose(out, np.full(4, -1 / 6))
    out, new = leafwise_tree(np.zeros((4, 2), dtype=int), g, h, codes, max_leaves=8, lam=1.0)  # nothing to split
    np.testing.assert_allclose(new, np.full(4, -1 / 6))


def test_ex3_splits_the_best_leaf_first():
    from ex3_leafwise import leafwise_tree

    # the right half needs three more cuts, the left half gains very little from any
    codes = np.arange(16)[:, None]
    target = np.array([0, 0, 0, 0, 0.1, 0.1, 0.1, 0.1, 40, 40, 60, 60, 80, 80, 130, 130.0])
    out, _ = leafwise_tree(codes, -target, np.ones(16), codes, max_leaves=5, lam=1e-9)
    np.testing.assert_allclose(out, np.r_[np.full(8, 0.05), target[8:]], atol=1e-6)
    out, _ = leafwise_tree(codes, -target, np.ones(16), codes, max_leaves=16, lam=1e-9)
    np.testing.assert_allclose(out, target, atol=1e-6)  # it stops at 6 leaves, since no other split gains anything


def xor_rows(n, seed):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 32, size=(n, 6))
    odds = np.where((codes[:, 0] > 10) == (codes[:, 1] > 20), 2.2, -2.2) - 1.0
    return codes, (rng.random(n) < 1 / (1 + np.exp(-odds))).astype(float), odds


def test_ex3_boosting_finds_an_interaction():
    from ex3_leafwise import boost_logistic

    codes, y, _ = xor_rows(1500, 0)
    codes_new, y_new, odds = xor_rows(3000, 1)
    before = (codes.copy(), y.copy())
    f = boost_logistic(codes, y, codes_new, rounds=60, rate=0.2, max_leaves=6)
    np.testing.assert_array_equal(codes, before[0])
    np.testing.assert_array_equal(y, before[1])

    def log_loss(f):
        return (np.logaddexp(0, f) - y_new * f).mean()

    assert np.shape(f) == (3000,)
    assert log_loss(f) < log_loss(odds) + 0.05, "much worse than the true probabilities"


def test_ex3_start_and_first_step():
    from ex3_leafwise import boost_logistic, leafwise_tree

    codes, y, _ = xor_rows(400, 2)
    share = y.mean()
    start = np.log(share / (1 - share))
    np.testing.assert_allclose(boost_logistic(codes, y, codes[:5], rounds=0), np.full(5, start))
    g, h = share - y, np.full(400, share * (1 - share))
    _, step = leafwise_tree(codes, g, h, codes[:50], 8, 1.0)
    np.testing.assert_allclose(boost_logistic(codes, y, codes[:50], rounds=1, rate=0.3), start + 0.3 * step)


def test_ex3_passes_on_its_settings():
    from ex3_leafwise import boost_logistic

    codes, y = np.array([[0], [1]]), np.array([0.0, 1.0])  # p = 1/2, so g = (1/2, -1/2) and h = 1/4
    out = boost_logistic(codes, y, codes, rounds=1, rate=1.0, max_leaves=2, lam=2.0)
    np.testing.assert_allclose(out, [-2 / 9, 2 / 9])
    out = boost_logistic(codes, y, codes, rounds=1, rate=1.0, max_leaves=1, lam=2.0)
    np.testing.assert_allclose(out, [0, 0], atol=1e-12)


def test_ex3_is_fast():
    from ex3_leafwise import leafwise_tree

    rng = np.random.default_rng(0)
    codes, g = rng.integers(0, 64, size=(50_000, 10)), rng.normal(size=50_000)
    start = time.perf_counter()
    leafwise_tree(codes, g, np.ones(50_000), codes[:10], max_leaves=32, lam=1.0)
    assert time.perf_counter() - start < 8.0, "build histograms, and search each leaf once"


# ---------------------------------------------------------------- 7.4
def test_ex4_every_tree_moves_every_row():
    from ex4_broken_booster import Booster

    x, y = np.repeat([[0.0], [1.0]], 40, axis=0), np.repeat([-1.0, 1.0], 40)
    model = Booster(max_trees=60).fit(x, y, x, 50 * y)  # this validation set always wants one more tree
    np.testing.assert_allclose(model.predict(x), y * (1 - 0.9**60), rtol=1e-6)  # each tree removes 10% of the error


def test_ex4_never_cuts_between_equal_values():
    from ex4_broken_booster import Booster

    for seed in range(20):
        rng = np.random.default_rng(seed)
        x, y = rng.integers(0, 3, size=(30, 2)).astype(float), rng.normal(size=30)
        model = Booster(rate=1.0, share=1.0, max_trees=1).fit(x, y, x, y)
        best = min(spread(y[x[:, j] < cut]) + spread(y[x[:, j] > cut]) for j in (0, 1) for cut in (0.5, 1.5))
        assert ((model.predict(x) - y) ** 2).sum() == pytest.approx(best)


def test_ex4_keeps_only_the_useful_trees():
    from ex4_broken_booster import Booster

    rng = np.random.default_rng(1)
    x, x_valid = rng.random((120, 3)), rng.random((200, 3))
    y, y_valid = x[:, 0] + rng.normal(size=120), x_valid[:, 0] + rng.normal(size=200)
    model = Booster(patience=10).fit(x, y, x_valid, y_valid)
    assert len(model.stumps) == np.argmin(model.errors) < 400
    assert ((model.predict(x_valid) - y_valid) ** 2).mean() == pytest.approx(min(model.errors))
    flat = Booster(patience=2).fit(x, np.ones(120), x, np.ones(120))  # no tree can help
    assert len(flat.errors) == 3 and flat.stumps == []


# ---------------------------------------------------------------- 7.5
def batch_pca(x, k):
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, vt[:k], s[:k] ** 2 / len(x)


def drifting(n, d, k, noise, seed=0):
    """Rows in k directions around a far mean, sorted so that the mean of the stream drifts."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, k)) * np.linspace(3, 1, k)
    z = z[np.argsort(z[:, 1])]
    return 20 + z @ np.linalg.qr(rng.normal(size=(d, k)))[0].T + noise * rng.normal(size=(n, d))


def test_ex5_exact_when_k_is_enough():
    from ex5_stream_pca import StreamPCA

    x = drifting(300, 25, 4, noise=0.0)
    model, start = StreamPCA(4), 0
    for size in (1, 2, 50, 1, 7, 100, 139):
        batch = x[start : start + size]
        model.update(batch)
        start += size
        mean, directions, variances = batch_pca(x[:start], 4)
        np.testing.assert_allclose(model.mean, mean)
        r = np.linalg.matrix_rank(x[:start] - mean, tol=1e-6)
        got = np.zeros(4)
        got[: len(model.variances)] = model.variances
        np.testing.assert_allclose(got[:r], variances[:r], atol=1e-8)
        space = np.asarray(model.directions)[:r]
        np.testing.assert_allclose(space.T @ space, directions[:r].T @ directions[:r], atol=1e-6)
    assert start == 300 and np.shape(model.directions) == (4, 25)
    two = [StreamPCA(2), StreamPCA(2)]  # models must not share their state
    two[0].update(x[:50])
    two[1].update(x[50:60])
    np.testing.assert_allclose(two[0].mean, x[:50].mean(axis=0))


def test_ex5_close_when_there_is_noise():
    from ex5_stream_pca import StreamPCA

    x = drifting(2000, 40, 5, noise=0.3)
    model = StreamPCA(8)
    for batch in np.array_split(x, 25):
        model.update(batch)
    c = x - x.mean(axis=0)
    kept = ((c @ np.asarray(model.directions)[:5].T) ** 2).sum()
    best = len(x) * batch_pca(x, 5)[2].sum()
    assert kept > 0.999 * best


def test_ex5_small_memory():
    from ex5_stream_pca import StreamPCA

    rng, model, start = np.random.default_rng(0), StreamPCA(5), time.perf_counter()
    tracemalloc.start()
    for _ in range(10):
        model.update(rng.normal(size=(20, 20_000)))
    rows = tracemalloc.get_traced_memory()[0] / (8 * 20_000)
    tracemalloc.stop()
    assert np.shape(model.directions) == (5, 20_000) and time.perf_counter() - start < 5.0
    assert rows < 80, f"the model keeps the memory of {rows:.0f} rows. The stream had 200"


# ---------------------------------------------------------------- 7.6
@pytest.fixture(scope="module")
def vectors():
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(12, 64))  # embeddings that live near 12 directions
    x = rng.normal(size=(6100, 12)) @ basis + 0.5 * rng.normal(size=(6100, 64))
    return x[:6000], x[6000:]


def test_ex6_codes_and_distances(vectors):
    from ex6_vector_search import PieceIndex

    x, queries = vectors
    index = PieceIndex(x[:1000], parts=4, k=32)
    codes = index.encode(x)
    assert np.shape(index.books) == (4, 32, 16) and codes.shape == (6000, 4) and codes.dtype == np.uint8
    close = index.decode(codes)
    for p in range(4):  # each piece uses the nearest entry of its own codebook
        piece = x[:200, 16 * p : 16 * p + 16]
        distance = ((piece[:, None] - index.books[p]) ** 2).sum(axis=2)
        np.testing.assert_allclose(((piece - close[:200, 16 * p : 16 * p + 16]) ** 2).sum(axis=1), distance.min(axis=1))
    for q, top in zip(queries[:10], [1, 20, 300, 6000, 20, 20, 20, 20, 20, 20]):
        want = np.sort(((close - q) ** 2).sum(axis=1))[:top]
        got = index.search(q, codes, top)
        np.testing.assert_allclose(((close[got] - q) ** 2).sum(axis=1), want)


def test_ex6_codes_above_127():
    from ex6_vector_search import PieceIndex

    x = np.arange(200.0)[:, None]
    index = PieceIndex(x, parts=1, k=200)  # each value is its own codebook entry
    codes = index.encode(x)
    assert [int(index.search(q, codes, 1)[0]) for q in x] == list(range(200))


def test_ex6_finds_the_neighbours(vectors):
    from ex6_vector_search import PieceIndex

    x, queries = vectors
    index = PieceIndex(x[:2000], parts=8, k=64)
    codes = index.encode(x)
    error = ((index.decode(codes[3000:]) - x[3000:]) ** 2).mean() / x[3000:].var()
    assert error < 0.36, f"the codes lose {error:.0%} of the variance of vectors that the codebooks never saw"
    hits = []
    for q in queries:
        nearest = np.argmin(((x - q) ** 2).sum(axis=1))
        hits.append(nearest in index.search(q, codes, 20))
    assert np.mean(hits) > 0.8, f"the true nearest vector is in the first 20 only {np.mean(hits):.0%} of the time"


def test_ex6_search_is_fast(vectors):
    from ex6_vector_search import PieceIndex

    x, queries = vectors
    index = PieceIndex(x[:500], parts=8, k=16)
    codes = np.tile(index.encode(x), (50, 1))  # 300,000 stored vectors
    start = time.perf_counter()
    for q in queries[:25]:
        assert len(index.search(q, codes, 10)) == 10
    assert time.perf_counter() - start < 1.5, "use a table of distances, and do not decode"


# ---------------------------------------------------------------- 7.7
def two_shapes(n, seed):
    """Two long, crossing groups of different shapes."""
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.35).astype(int)
    x = rng.normal(size=(n, 2)) * [4.0, 0.5]
    turned = x @ np.array([[0.6, 0.8], [-0.8, 0.6]]) + [2.0, 2.0]
    return np.where(label[:, None] == 1, turned, x), label


def test_ex7_unlabeled_rows_help():
    from ex7_few_labels import fit_few_labels

    x, truth = two_shapes(1500, 0)
    labels = np.full(1500, -1)
    for k in (0, 1):
        labels[np.flatnonzero(truth == k)[:6]] = k  # 12 labels
    before = labels.copy()
    share, mean, cov, r, history = fit_few_labels(x, labels, 2)
    np.testing.assert_array_equal(labels, before)
    assert share[1] == pytest.approx(0.35, abs=0.04)
    np.testing.assert_allclose(mean, [[0, 0], [2, 2]], atol=0.6)
    np.testing.assert_allclose(cov[0], [[16, 0], [0, 0.25]], atol=2.0)
    hidden = labels < 0
    assert (r.argmax(axis=1) == truth)[hidden].mean() > 0.9
    np.testing.assert_allclose(r[~hidden], np.eye(2)[labels[~hidden]])
    np.testing.assert_allclose(r.sum(axis=1), 1.0)
    assert len(history) == 100 and (np.diff(history) > -1e-3).all(), "unexpected large drop on this particular data set"


@pytest.mark.parametrize("floor", [0.0, 0.5])
def test_ex7_one_step_by_hand(floor):
    from ex7_few_labels import fit_few_labels

    x, labels = np.array([[0.0], [2.0], [3.0]]), np.array([0, 1, -1])
    share, mean, cov, r, history = fit_few_labels(x, labels, 2, steps=1, floor=floor)
    var = 14 / 9 + floor  # of 0, 2 and 3, around 5/3
    density = np.exp(-(np.array([9.0, 1.0])) / (2 * var)) / np.sqrt(2 * np.pi * var)  # of x = 3 in each class
    a, b = density / density.sum()
    np.testing.assert_allclose(share, [(1 + a) / 3, (1 + b) / 3])
    np.testing.assert_allclose(mean[:, 0], [3 * a / (1 + a), (2 + 3 * b) / (1 + b)])
    want = 2 * np.log(0.5 / np.sqrt(2 * np.pi * var)) + np.log(0.5 * density.sum())
    assert history == pytest.approx([want])
    m, v = mean[:, 0], cov[:, 0, 0]
    spreads = np.array([(m[0] ** 2 + a * (3 - m[0]) ** 2) / (1 + a), ((2 - m[1]) ** 2 + b * (3 - m[1]) ** 2) / (1 + b)])
    np.testing.assert_allclose(v, spreads + floor)  # around the new means
    joint = share / np.sqrt(v) * np.exp(-((3 - m) ** 2) / (2 * v))
    np.testing.assert_allclose(r, [[1, 0], [0, 1], joint / joint.sum()])  # r belongs to the returned parameters
    known = share / np.sqrt(v) * np.exp(-((np.array([0.0, 2.0]) - m) ** 2) / (2 * v))
    after = np.log(known).sum() + np.log(joint.sum()) - 1.5 * np.log(2 * np.pi)
    two_steps = fit_few_labels(x, labels, 2, steps=2, floor=floor)[4]
    np.testing.assert_allclose(two_steps, [want, after])


def test_ex7_many_dimensions():
    from ex7_few_labels import fit_few_labels

    rng = np.random.default_rng(1)
    truth = rng.integers(0, 3, size=900)
    x = 30 * rng.normal(size=(900, 100)) + 12 * rng.normal(size=(3, 100))[truth]  # densities far below 1e-200
    labels = np.where(np.arange(900) < 60, truth, -1)
    with np.errstate(all="raise"):
        share, mean, cov, r, history = fit_few_labels(x, labels, 3, steps=20, floor=1.0)
    assert np.isfinite(history).all() and np.isfinite(r).all()
    assert (np.diff(history) > -1e-3 * abs(history[0])).all()


# ---------------------------------------------------------------- challenge
def unlabeled_world(seed):
    """Twelve groups of unequal sizes, four classes, columns in wild units, and one constant column."""
    rng = np.random.default_rng(seed)
    class_of = rng.permutation(np.arange(12) % 4)
    centers = 3 * rng.normal(size=(12, 8))
    group = rng.choice(12, 2400, p=rng.dirichlet(np.full(12, 60.0)))
    x = (centers[group] + rng.normal(size=(2400, 8))) * np.logspace(-3, 3, 8) + 5
    return np.insert(x, 3, 7.0, axis=1), class_of[group]


@pytest.mark.parametrize("seed", [0, 3, 4])
def test_challenge_twelve_questions(seed):
    import challenge07

    used = names_in(challenge07) & {"clusters", "components", "cart", "forest", "boost", "sklearn", "kmeans2"}
    assert not used, f"write it yourself: found {used}"
    x, truth = unlabeled_world(seed)
    asked = []

    def ask(row):
        asked.append(int(row))
        assert len(asked) <= 12, "you have only twelve questions"
        return int(truth[row])

    start = time.perf_counter()
    labels = challenge07.label_all(x.copy(), ask, 12)
    assert time.perf_counter() - start < 30 and np.shape(labels) == (2400,)
    right = (np.asarray(labels) == truth).mean()
    assert right > 0.97, f"{right:.1%} correct with {len(asked)} questions"



def test_ex2_zero_gain_and_integer_threshold() -> None:
    from ex2_missing_split import best_split_missing

    x = np.array([0, 0, 1, 1])[:, None]
    assert best_split_missing(x, np.array([0, 1, 0, 1])) == (0., -1, 0., False)
    x = np.array([[100], [110]], dtype=np.int8)
    gain, feature, cut, _ = best_split_missing(x, np.arange(2.))
    assert feature == 0 and gain == pytest.approx(.5) and 100 <= cut < 110



def test_ex7_positive_floor_can_lower_likelihood() -> None:
    from ex7_few_labels import fit_few_labels

    x, labels = np.array([-2., 3., -1., 1.])[:, None], np.array([0, 1, -1, -1])
    history = fit_few_labels(x, labels, 2, steps=8, floor=.001)[4]
    np.testing.assert_allclose(history[6:8], [-7.0518271612, -7.0518273676], rtol=0, atol=1e-8)
    assert history[7] < history[6], "with a positive floor, the likelihood can fall"
