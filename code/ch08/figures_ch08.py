import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), *(str(ROOT / f"ch{c:02}") for c in (1, 6, 7, 8))]
from calibration import ece, fit_temperature, reliability
from figstyle import BLUE, GREY, ORANGE, RED, plt, save
from judge import train_judge
from ranking import average_precision, counts_by_threshold, roc
from scipy.special import expit


def splits() -> None:
    """Twenty-four rows of six users over time, cut in three ways."""
    rng = np.random.default_rng(3)
    user, day = np.repeat(np.arange(6), 4), np.concatenate([np.sort(rng.choice(20, 4, replace=False)) for _ in range(6)])
    parts = {"random rows": rng.permutation(24) < 6, "whole users": np.isin(user, [1, 4]), "later days": day >= 14}
    asks = ["known users, same period", "new users", "known users, later"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.9), sharey=True)
    for ax, (title, test), ask in zip(axes, parts.items(), asks):
        ax.scatter(day[~test], user[~test], s=34, color=GREY)
        ax.scatter(day[test], user[test], s=34, color=RED, marker="s")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(f"day\n{ask}", fontsize=9)
        ax.set(xticks=[], yticks=range(6), yticklabels=[f"user {u + 1}" for u in range(6)], ylim=(-0.6, 5.6))
        ax.tick_params(labelsize=8.5, length=0)
    fig.tight_layout(w_pad=1.2)
    save(fig, "ch08-splits")


def curves() -> None:
    rng = np.random.default_rng(0)
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(7.4, 2.5))
    score, y = np.array([0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2]), np.array([1, 0, 1, 0, 1, 0, 0])
    fpr, tpr, area = roc(score, y)
    left.fill_between(fpr, tpr, color=BLUE, alpha=0.15, lw=0)
    left.plot(fpr, tpr, "-o", color=BLUE, ms=4, lw=1.5)
    left.plot([0, 1], [0, 1], ":", color=GREY, lw=1)
    left.text(0.42, 0.28, f"area {area:.2f}", color=BLUE, fontsize=9)
    left.set_title("seven examples", fontsize=9.5)
    positive, negative = rng.normal(1.5, 1, 20_000), rng.normal(0, 1, 20_000)
    for count, color, name in ((20_000, BLUE, "1 in 2"), (2222, ORANGE, "1 in 10"), (202, RED, "1 in 100")):
        s, label = np.r_[positive[:count], negative], np.r_[np.ones(count), np.zeros(20_000)]
        a, b, auc = roc(s, label)
        middle.plot(a, b, color=color, lw=1.3)
        tp, fp = counts_by_threshold(s, label)
        right.plot(tp[5:] / count, tp[5:] / (tp + fp)[5:], color=color, lw=1.3)
        print(f"{name}: AUC {auc:.3f}, average precision {average_precision(s, label):.3f}")
        right.text(*{"1 in 2": (0.42, 0.74), "1 in 10": (0.50, 0.49), "1 in 100": (0.32, 0.20)}[name], name, color=color, fontsize=9)
    middle.plot([0, 1], [0, 1], ":", color=GREY, lw=1)
    middle.set_title("one model, three base rates", fontsize=9.5)
    right.set_title("the same three", fontsize=9.5)
    for ax in (left, middle):
        ax.set(xlabel="false positive rate", ylabel="recall")
    right.set(xlabel="recall", ylabel="precision")
    for ax in (left, middle, right):
        ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.04), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    fig.tight_layout(w_pad=1.0)
    save(fig, "ch08-curves")


def diagrams() -> None:
    """The judge of Section 8.7 before and after one number is fitted, and the ECE of a perfect model."""
    data = train_judge(0)
    log_odds, good = data["validation"]
    t = fit_temperature(np.column_stack([np.zeros(len(good)), log_odds]), good)
    log_odds, good = data["test"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for ax, divide, title in zip(axes, (1.0, t), ("as trained", f"log-odds divided by {t:.1f}")):
        sure, right = expit(abs(log_odds) / divide), (log_odds > 0) == good
        rows, mean_p, mean_y = reliability(sure, right).T
        ax.plot([0.5, 1], [0.5, 1], ":", color=GREY, lw=1)
        ax.plot(mean_p, mean_y, "-", color=RED if divide == 1 else BLUE, lw=1.3)
        ax.scatter(mean_p, mean_y, s=6 + 90 * rows / rows.sum(), color=RED if divide == 1 else BLUE)
        ax.text(0.52, 0.94, f"ECE {ece(sure, right):.3f}", fontsize=9)
        ax.set_title(title, fontsize=9.5)
        ax.set(xlabel="stated confidence", xlim=(0.48, 1.02), ylim=(0.42, 1.02), xticks=[0.5, 0.75, 1], yticks=[0.5, 0.75, 1])
    axes[0].set_ylabel("share that is right")
    rng, bins = np.random.default_rng(0), np.array([2, 5, 10, 20, 50, 100])
    for n, color in ((500, RED), (5000, BLUE)):
        found = [np.mean([ece(p, rng.random(n) < p, b) for p in rng.random((100, n))]) for b in bins]
        axes[2].loglog(bins, found, "-o", color=color, ms=3.5, lw=1.3)
        axes[2].text(*((2.2, 0.085) if n == 500 else (15, 0.0105)), f"{n:,} rows", color=color, fontsize=9)
        print(n, dict(zip(bins.tolist(), np.round(found, 4).tolist())))
    axes[2].set_title("ECE of a perfect model", fontsize=9.5)
    axes[2].set(xlabel="bins", xticks=[2, 10, 100], xticklabels=[2, 10, 100], yticks=[0.01, 0.03, 0.1], yticklabels=["0.01", "0.03", "0.10"])
    axes[2].minorticks_off()
    fig.tight_layout(w_pad=1.0)
    save(fig, "ch08-calibration")


if __name__ == "__main__":
    for make in (splits, curves, diagrams):
        make()
