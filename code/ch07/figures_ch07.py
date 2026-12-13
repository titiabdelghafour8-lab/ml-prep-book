import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ch07")]
from boost import boost, staged_errors
from cart import grow, predict
from clusters import kmeans, spread_start
from components import PCA
from figstyle import BLUE, GREEN, GREY, INK, ORANGE, RED, plt, save
from forest import fit_forest
from tables import friedman, friedman_truth


def moons(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two curved classes that overlap."""
    angle, label = np.pi * rng.random(n), rng.integers(0, 2, size=n)
    x = np.column_stack([np.cos(angle), np.sin(angle)])
    x[label == 1] = [1.0, 0.4] - x[label == 1]
    return x + 0.28 * rng.normal(size=(n, 2)), label


def planes():
    a, b = np.meshgrid(np.linspace(-1.9, 2.9, 300), np.linspace(-1.5, 1.9, 300))
    grid = np.column_stack([a.ravel(), b.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.1))
    titles = ["a tree on 150 examples", "a tree on 150 others", "300 trees, averaged"]
    for i, (ax, title) in enumerate(zip(axes, titles)):
        x, label = moons(150, np.random.default_rng(1 if i == 2 else i + 1))
        y = label[:, None].astype(float)
        score = predict(grow(x, y), grid) if i < 2 else fit_forest(x, y, 300, tries=1)(grid)
        ax.imshow(score.reshape(a.shape), origin="lower", extent=(-1.9, 2.9, -1.5, 1.9), vmin=0, vmax=1, cmap="RdBu",
                  alpha=0.55, aspect="auto", interpolation="nearest")
        ax.scatter(*x.T, c=np.where(label == 1, BLUE, RED), s=4)
        ax.set_title(title, fontsize=9.5)
        ax.set(xticks=[], yticks=[])
    fig.tight_layout(w_pad=0.8)
    save(fig, "ch07-planes")


def averages(sets: int = 60, rows: int = 200, trees: int = 40):
    """Variance of an average of B trees over many training sets, against the formula. Takes a few minutes."""
    x_new = np.random.default_rng(0).random((400, 10))
    truth = friedman_truth(x_new)
    sizes = np.array([1, 2, 3, 5, 10, 20, 40])
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for tries, color in ((10, RED), (3, BLUE)):
        p = np.zeros((sets, trees, 400))
        for s in range(sets):
            x, y = friedman(rows, np.random.default_rng(1000 + s))
            forest = fit_forest(x, y[:, None], trees, tries=tries, seed=s)
            p[s] = [predict(tree, x_new)[:, 0] for tree in forest.trees]
        c = p - p.mean(axis=0)  # each tree against its average over the training sets
        var = (c**2).sum(axis=0).mean() / (sets - 1)
        rho = (c[:, 0::2] * c[:, 1::2]).sum(axis=0).mean() / (sets - 1) / var  # from pairs of trees only
        measured = [p[:, :b].mean(axis=1).var(axis=0, ddof=1).mean() for b in sizes]
        bias = ((p.mean(axis=(0, 1)) - truth) ** 2).mean()
        print(f"tries {tries}: variance {var:.2f}, rho {rho:.3f}, floor {rho * var:.2f}, bias^2 {bias:.2f}")
        print("   measured", dict(zip(sizes.tolist(), np.round(measured, 2).tolist())))
        print("   formula ", np.round(rho * var + (1 - rho) * var / sizes, 2))
        b = np.geomspace(1, 40, 200)
        ax.loglog(b, rho * var + (1 - rho) * var / b, color=color, lw=1.4)
        ax.loglog(sizes, measured, "o", color=color, ms=4.5)
        ax.axhline(rho * var, color=color, lw=0.8, ls=":")
    ax.text(1.5, 13.5, "3 random features per split", color=BLUE, fontsize=9)
    ax.text(1.02, 4.2, "all features", color=RED, fontsize=9)
    ax.set(xlabel="trees in the average", ylabel="variance", xticks=[1, 2, 5, 10, 20, 40],
           xticklabels=[1, 2, 5, 10, 20, 40], yticks=[0.5, 1, 2, 5, 10], yticklabels=["0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    save(fig, "ch07-averages")


def rates(sets: int = 5, rounds: int = 600):
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for rate, color, spot in ((1.0, RED, 23.1), (0.3, ORANGE, 15.6), (0.1, BLUE, 13.8), (0.03, GREEN, 12.0)):
        curves = []
        for s in range(sets):
            rng = np.random.default_rng(s)
            x, y = friedman(300, rng, noise=3.0)
            x_new, y_new = friedman(4000, rng, noise=3.0)
            model = boost(x, lambda f: (f - y, np.ones(len(f))), rounds=rounds, rate=rate)
            curves.append(staged_errors(model, x_new, y_new))
        mean = np.mean(curves, axis=0)
        print(f"rate {rate}: best {mean.min():.2f} after {mean.argmin()} trees, {mean[-1]:.2f} after {rounds}")
        ax.plot(np.arange(1, rounds + 1), mean[1:], color=color, lw=1.5)
        ax.text(660, spot, f"rate {rate}", color=color, fontsize=9, va="center")
    ax.axhline(9, color=INK, lw=0.8, ls=":")
    ax.text(1, 9.2, "noise", fontsize=9, color=INK)
    ax.set(xscale="log", xlabel="trees", ylabel="error on new data", ylim=(8, 30), xlim=(0.9, 620), xticks=[1, 10, 100, 600],
           xticklabels=[1, 10, 100, 600])
    ax.minorticks_off()
    save(fig, "ch07-rates")


def clusters():
    rng = np.random.default_rng(0)
    grid = np.array([(4.0 * i, 4.0 * j) for i in range(3) for j in range(3)])
    blobs = grid[np.repeat(np.arange(9), 90)] + 0.5 * rng.normal(size=(810, 2))
    runs = [kmeans(blobs, blobs[rng.choice(810, 9, replace=False)]) for _ in range(20)]
    bad = sorted(runs, key=lambda run: run[2])[14]
    long = rng.normal(size=(400, 2)) * [5.0, 0.5] + np.repeat([[0, 0], [0, 4.0]], 200, axis=0)
    cut = min((kmeans(long, spread_start(long, 2, rng)) for _ in range(10)), key=lambda run: run[2])
    scaled = long / long.std(axis=0)
    good = min((kmeans(scaled, spread_start(scaled, 2, rng)) for _ in range(10)), key=lambda run: run[2])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    colors = np.array([BLUE, RED, ORANGE, GREEN, GREY, "#7a4fa3", "#8c6d31", "#2a9fb5", "#d05a9c"])
    for ax, points, run, title in zip(axes, (blobs, long, scaled), (bad, cut, good),
                                      ("a bad start", "long groups", "long groups, scaled")):
        ax.scatter(*points.T, c=colors[run[1]], s=3)
        ax.plot(*run[0].T, "+", color=INK, ms=10, mew=1.8)
        ax.set_title(title, fontsize=9.5)
        ax.set(xticks=[], yticks=[])
    axes[1].set(aspect="equal", xlim=(-15, 15), ylim=(-9.5, 13.5))
    fig.tight_layout(w_pad=0.8)
    save(fig, "ch07-clusters")


def spectrum():
    rng = np.random.default_rng(0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    points = rng.normal(size=(40, 2)) * [2.0, 0.55] @ np.array([[0.89, 0.456], [-0.456, 0.89]])
    points -= points.mean(axis=0)
    pca = PCA.fit(points, 1)
    shadow = pca.decode(pca.encode(points))
    for p, q in zip(points, shadow):
        left.plot(*np.array([p, q]).T, color=RED, lw=0.8)
    end = 5.2 * pca.directions[0]
    left.plot([-end[0], end[0]], [-end[1], end[1]], color=GREY, lw=1)
    left.plot(*points.T, "o", color=INK, ms=3)
    left.plot(*shadow.T, "o", color=BLUE, ms=3)
    left.set(xticks=[], yticks=[], aspect="equal")
    left.set_title("points and their projections", fontsize=9.5)
    x = rng.normal(size=(200, 3)) * [3, 2, 1.5] @ np.linalg.qr(rng.normal(size=(30, 3)))[0].T
    x += rng.normal(size=(200, 30))
    mixed = np.column_stack([rng.permutation(column) for column in x.T])
    real, shuffled = PCA.fit(x, 30).variances, PCA.fit(mixed, 30).variances
    print("spectrum", real[:5].round(2), "shuffled", shuffled[:5].round(2))
    right.plot(range(1, 31), real, "-o", color=BLUE, ms=3, lw=1.2)
    right.plot(range(1, 31), shuffled, "-o", color=GREY, ms=3, lw=1.2)
    right.text(4.3, 5.2, "data", color=BLUE, fontsize=9)
    right.text(12, 2.2, "each column shuffled", color=GREY, fontsize=9)
    right.set(xlabel="component", ylabel="variance", ylim=(0, None))
    fig.tight_layout(w_pad=1.5)
    save(fig, "ch07-spectrum")


if __name__ == "__main__":
    for make in (planes, rates, clusters, spectrum, averages):
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
