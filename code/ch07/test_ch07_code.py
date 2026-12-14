import numpy as np
import pytest
from boost import boost, make_bins, newton_tree, staged_errors
from cart import best_split, grow, leaves, predict
from clusters import em, kmeans, spread_start
from components import PCA
from forest import fit_forest, out_of_bag, permutation_importance, split_importance
from tables import friedman


def squares(y):
    return lambda f: (f - y, np.ones(len(f)))


def test_split_of_the_chapter():
    x, y = np.arange(1.0, 7)[:, None], np.array([2.0, 1, 3, 8, 7, 9])[:, None]
    assert best_split(x, y) == (pytest.approx(54), 0, 3.5)


def test_best_split_against_every_threshold():
    rng = np.random.default_rng(0)
    for k in (1, 3):  # numbers, then one-hot classes
        x = np.column_stack([rng.normal(size=30), rng.integers(0, 4, size=30)])
        y = rng.normal(size=(30, 1)) if k == 1 else np.eye(3)[rng.integers(0, 3, size=30)]

        def spread(rows):
            return ((rows - rows.mean(axis=0)) ** 2).sum()

        gains = [spread(y) - spread(y[x[:, j] <= t]) - spread(y[x[:, j] > t])
                 for j in (0, 1) for t in np.unique(x[:, j])[:-1]]
        assert best_split(x, y)[0] == pytest.approx(max(gains))


def test_gini_is_squared_error_on_one_hot_labels():
    y = np.eye(3)[[0, 0, 0, 1, 1, 2]]
    shares = y.mean(axis=0)
    assert ((y - shares) ** 2).sum() / 6 == pytest.approx(1 - (shares**2).sum())


def test_full_tree_copies_the_training_data():
    x, y = friedman(200, np.random.default_rng(0))
    tree = grow(x, y[:, None])
    np.testing.assert_allclose(predict(tree, x)[:, 0], y)
    assert leaves(tree) == 200 and leaves(grow(x, y[:, None], depth=3)) == 8
    assert leaves(grow(np.ones((20, 2)), y[:20, None])) == 1  # nothing to split


def test_forest_and_out_of_bag():
    rng = np.random.default_rng(0)
    (x, y), (x_new, y_new) = friedman(200, rng), friedman(1000, rng)
    forest = fit_forest(x, y[:, None], trees=40)
    seen = (forest.bags > 0).mean()
    assert seen == pytest.approx(1 - np.exp(-1), abs=0.01)
    new = ((forest(x_new)[:, 0] - y_new) ** 2).mean()
    held = ((out_of_bag(forest, x)[:, 0] - y) ** 2).mean()
    one = ((predict(forest.trees[0], x_new)[:, 0] - y_new) ** 2).mean()
    assert new < 0.6 * one and held == pytest.approx(new, rel=0.3)


def test_importance_traps():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.integers(0, 2, 300), rng.random(300)])
    y = (0.5 * x[:, 0] + rng.normal(size=300))[:, None]
    forest = fit_forest(x, y, trees=30, tries=1)
    share = split_importance(forest.trees, 2)
    assert share.sum() == pytest.approx(1) and share[1] > share[0]  # the random column wins
    x_new = np.column_stack([rng.integers(0, 2, 4000), rng.random(4000)])
    rise = permutation_importance(forest, x_new, (0.5 * x_new[:, 0] + rng.normal(size=4000))[:, None])
    assert rise[0] > 0.05 > rise[1]


def test_bins_respect_thresholds():
    x = np.random.default_rng(0).normal(size=(500, 2))
    x[:, 1] = x[:, 1].round()
    codes, edges = make_bins(x, count=8)
    for j in range(2):
        for b, edge in enumerate(edges[j]):
            np.testing.assert_array_equal(codes[:, j] <= b, x[:, j] <= edge)


def test_newton_tree_by_hand():
    x, y = np.arange(1.0, 7)[:, None], np.array([2.0, 1, 3, 8, 7, 9])
    codes, edges = make_bins(x)
    tree = newton_tree(codes, edges, 5 - y, np.ones(6), depth=1, lam=0.0001)
    assert tree.gain == pytest.approx(27, rel=1e-3)
    np.testing.assert_allclose(predict(tree, x)[:, 0], [-3, -3, -3, 3, 3, 3], rtol=1e-3)
    tree = newton_tree(codes, edges, 5 - y, np.ones(6), depth=1, lam=1.0)
    assert tree.left.value[0] == pytest.approx(-9 / 4)


def test_boosting_beats_its_parts():
    rng = np.random.default_rng(0)
    (x, y), (x_new, y_new) = friedman(400, rng), friedman(1000, rng)
    model = boost(x, squares(y), rounds=200)
    errors = staged_errors(model, x_new, y_new)
    assert errors[-1] == pytest.approx(((model(x_new) - y_new) ** 2).mean())
    assert errors[0] > 20 and errors[-1] < 4
    assert model.start == pytest.approx(y.mean())


def test_kmeans_never_raises_the_cost_and_can_get_stuck():
    corners = np.array([[0.0, 0], [0, 1], [4, 0], [4, 1]])
    assert kmeans(corners, corners[[0, 1]])[2] == 16 and kmeans(corners, corners[[0, 2]])[2] == 1
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    start = spread_start(x, 6, rng)
    costs = [kmeans(x, start, steps=s)[2] for s in range(1, 15)]
    assert (np.diff(costs) <= 1e-9).all()


def test_em_climbs_and_collapses():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 300), rng.normal(5, 0.5, 100)])
    mean, var, share, history = em(x, np.array([-1.0, 1.0]), np.ones(2), np.full(2, 0.5))
    assert (np.diff(history) >= -1e-9).all()
    np.testing.assert_allclose(mean, [0, 5], atol=0.2)
    np.testing.assert_allclose(share, [0.75, 0.25], atol=0.03)
    few = np.array([1.0, 2, 3, 4, 10])
    start = (np.array([2.0, 10]), np.ones(2), np.full(2, 0.5))
    assert em(few, *start, steps=1)[1][1] == pytest.approx(4e-6, rel=0.05)
    with np.errstate(all="ignore"):
        assert np.isnan(em(few, *start, steps=3)[1]).all()


def test_pca_example_and_both_views():
    x = np.array([[2.0, 1], [1, 2], [-1, -2], [-2, -1]])
    np.testing.assert_allclose(PCA.fit(x, 2).variances, [4.5, 0.5])
    x = np.random.default_rng(0).normal(size=(100, 6)) @ np.random.default_rng(1).normal(size=(6, 6)) + 9
    pca = PCA.fit(x, 2)
    error = ((x - pca.decode(pca.encode(x))) ** 2).sum(axis=1).mean()
    assert error + pca.variances.sum() == pytest.approx(x.var(axis=0).sum())
    white = PCA.fit(x, 6).encode(x, whiten=True)
    np.testing.assert_allclose(np.cov(white.T, bias=True), np.eye(6), atol=1e-9)


def test_same_results_as_scikit_learn():
    tree = pytest.importorskip("sklearn.tree")
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA as Reference

    rng = np.random.default_rng(0)
    (x, y), (x_new, _) = friedman(300, rng), friedman(300, rng)
    theirs = tree.DecisionTreeRegressor(max_depth=4).fit(x, y).predict(x_new)
    np.testing.assert_allclose(predict(grow(x, y[:, None], depth=4), x_new)[:, 0], theirs)
    label = (y > y.mean()).astype(int)
    theirs = tree.DecisionTreeClassifier(max_depth=3).fit(x, label).predict_proba(x_new)
    np.testing.assert_allclose(predict(grow(x, np.eye(2)[label], depth=3), x_new), theirs)
    start = x[:5]
    assert kmeans(x, start)[2] == pytest.approx(KMeans(5, init=start, n_init=1, tol=0).fit(x).inertia_)
    ours, reference = PCA.fit(x, 3), Reference(3).fit(x)
    np.testing.assert_allclose(np.abs(ours.directions), np.abs(reference.components_))


def test_awkward_inputs():
    x = np.array([[0.0], [1.0]])
    for offset, step in ((1e8, 1.0), (1e6, 0.01)):  # large targets, small differences
        assert best_split(x, np.array([[offset], [offset + step]]))[0] == pytest.approx(step**2 / 2, rel=1e-4)
    near = np.array([[1.0000000000000002], [1.0000000000000004]])  # their middle rounds to the larger one
    np.testing.assert_array_equal(predict(grow(near, x), near), x)
    forest = fit_forest(x, np.ones((2, 1)), trees=1)
    np.testing.assert_array_equal(np.isnan(out_of_bag(forest, x))[:, 0], forest.bags[0] > 0)
    np.testing.assert_array_equal(split_importance(forest.trees, 1), [0.0])
    assert kmeans(np.array([[0], [1]]), np.array([[0]]))[2] == 0.5  # whole numbers in, a fractional center out
    assert len(spread_start(np.ones((3, 1)), 2, np.random.default_rng(0))) == 2



def test_overflowing_integer_midpoint_and_leaf_penalty() -> None:
    x = np.array([[100], [110]], dtype=np.int8)
    y = np.arange(2.)
    gain, _, cut = best_split(x, y[:, None])
    assert gain == pytest.approx(.5) and 100 <= cut < 110
    with pytest.raises(ValueError):
        boost(np.arange(4.)[:, None], squares(np.array([0, 1, 10, 11])), lam=0)
