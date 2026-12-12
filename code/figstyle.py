"""Shared look and saving for every chapter figure."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "book" / "figures"
INK, BLUE, RED, GREY, ORANGE, GREEN = "#1f2933", "#1d5fa8", "#b3361e", "#7b8794", "#d9822b", "#3f8f5f"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "path"})


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(Path(__file__).resolve().parents[1] / "dist" / f"{name}.png", bbox_inches="tight", dpi=110)
    plt.close(fig)
