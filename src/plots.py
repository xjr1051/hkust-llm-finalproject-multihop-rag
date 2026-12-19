"""Report figures (static PNG).

Follows the data-viz method: categorical hues in a fixed validated order for the
four real methods (blue, orange, aqua, yellow), the oracle diagnostic rendered as
a dashed neutral reference, recessive grid/axes, and a legend for identity
(never color alone).  Figures are static, so the legend + axis labels stand in
for the table view.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Validated categorical slots (light surface) in fixed order, plus a neutral
# reference ink for the oracle diagnostic.
METHOD_COLORS: dict[str, str] = {
    "direct": "#257de0",
    "verify": "#f47230",
    "independent": "#00b894",
    "joint": "#f2a600",
    "oracle": "#8a8a8a",
}
METHOD_ORDER = ["direct", "verify", "independent", "joint", "oracle"]
METHOD_LABELS = {
    "direct": "Direct",
    "verify": "Verify",
    "independent": "Independent filter",
    "joint": "Joint selection",
    "oracle": "Oracle (upper bound)",
}

_SURFACE = "#ffffff"
_INK = "#191919"
_INK2 = "#666666"
_GRID = "#e7e7e7"
_AXIS = "#c2c2c2"

_XLABEL = "Distractor density (similar / 8)"


def _style_axes(ax: Any, ymax: float = 1.0) -> None:
    ax.set_facecolor(_SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_AXIS)
    ax.spines["bottom"].set_color(_AXIS)
    ax.tick_params(colors=_INK2, labelsize=9)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.set_ylim(0, ymax)
    for s in ("x", "y"):
        ax.tick_params(axis=s, length=3)


def line_vs_density(
    summary: pd.DataFrame, metric_col: str, ylabel: str, out_path: str | Path, ymax: float = 1.0
) -> None:
    """One line per method, x = distractor density, y = a 0..1 metric."""
    densities = sorted(summary["density"].unique())
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=150)
    for method in METHOD_ORDER:
        sub = summary[summary["method"] == method]
        if sub.empty:
            continue
        sub = sub.sort_values("density")
        ls = "--" if method == "oracle" else "-"
        ax.plot(
            sub["density"],
            sub[metric_col],
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
            linestyle=ls,
            linewidth=2.0,
            alpha=0.85 if method == "oracle" else 1.0,
            marker="o",
            markersize=4.5,
        )
    _style_axes(ax, ymax=ymax)
    ax.set_xticks(densities)
    ax.set_xlabel(_XLABEL, color=_INK, fontsize=10)
    ax.set_ylabel(ylabel, color=_INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK2, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def accuracy_vs_density(summary: pd.DataFrame, out_path: str | Path) -> None:
    line_vs_density(summary, "answer_f1", "Answer F1", out_path)


def em_vs_density(summary: pd.DataFrame, out_path: str | Path) -> None:
    line_vs_density(summary, "answer_em", "Answer EM", out_path)


def precision_vs_density(summary: pd.DataFrame, out_path: str | Path) -> None:
    line_vs_density(summary, "ev_precision", "Evidence precision", out_path)


def recall_vs_density(summary: pd.DataFrame, out_path: str | Path) -> None:
    line_vs_density(summary, "ev_recall", "Evidence recall", out_path)


def evidence_vs_density(summary: pd.DataFrame, out_path: str | Path) -> None:
    line_vs_density(summary, "ev_retention", "Complete evidence retention", out_path)


def accuracy_vs_cost(per_method: pd.DataFrame, out_path: str | Path) -> None:
    """Accuracy vs. mean input tokens per method at the highest density."""
    dens = per_method["density"].max()
    sub = per_method[per_method["density"] == dens]
    fig, ax = plt.subplots(figsize=(5.4, 3.5), dpi=150)
    for method in METHOD_ORDER:
        row = sub[sub["method"] == method]
        if row.empty:
            continue
        x = row["input_tokens"].iloc[0]
        y = row["answer_f1"].iloc[0]
        ax.scatter(
            [x],
            [y],
            color=METHOD_COLORS[method],
            s=46,
            edgecolors=_SURFACE,
            linewidths=1.0,
            zorder=3,
        )
        ax.annotate(
            METHOD_LABELS[method],
            (x, y),
            xytext=(6, 5),
            textcoords="offset points",
            color=_INK,
            fontsize=9,
        )
    _style_axes(ax)
    ax.set_xlabel("Mean input tokens", color=_INK, fontsize=10)
    ax.set_ylabel("Answer F1", color=_INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)
