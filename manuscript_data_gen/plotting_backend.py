"""Typography shared with the prior manuscript."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Iterable
COLORS = {
    "GPD": "#3F6F98",
    "SRDD": "#4F8A70",
    "FC-IMA": "#B45A45",
    "OGM": "#777472",
    "SG": "#4D4D4D",
    "Derand": "#A48974",
    "LCS": "#89796C",
    "AP": "#B89A7E",
}
MARKERS = {
    "GPD": "*",
    "SRDD": "D",
    "FC-IMA": "o",
    "OGM": "v",
    "SG": "s",
    "Derand": "^",
    "LCS": "o",
    "AP": "P",
}
LINESTYLES = {
    "GPD": "-",
    "SRDD": "-",
    "FC-IMA": (0, (3, 1, 1, 1)),
    "OGM": ":",
    "SG": "--",
    "Derand": "-.",
    "LCS": "--",
    "AP": "--",
}


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.0,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, directory: Path, stem: str) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for suffix in ("pdf", "png"):
        path = directory / f"{stem}.{suffix}"
        fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=0.03)
        paths.append(path)
    return paths


def line(
    ax: plt.Axes,
    x: Iterable[float],
    y: Iterable[float],
    method: str,
    **kwargs,
) -> None:
    highlighted = method in {"GPD", "SRDD"}
    ax.plot(
        list(x),
        list(y),
        color=COLORS[method],
        marker=MARKERS[method],
        linestyle=LINESTYLES[method],
        linewidth=1.65 if highlighted else 1.05,
        markersize=4.8 if method == "GPD" else (4.0 if highlighted else 3.4),
        markeredgewidth=0.65,
        alpha=1.0 if highlighted else 0.82,
        zorder=5 if highlighted else 2,
        label=method,
        **kwargs,
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.annotate(
        label,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(-28, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        fontweight="normal",
        fontsize=10,
    )
