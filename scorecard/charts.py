"""Matplotlib figures for the notebook. Each function takes data and returns a figure.

Colour follows the model in every chart: the scorecard is always blue and
gradient boosting is always orange. Grey is for reference lines.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

BLUE, ORANGE = "#257de0", "#f47230"
MODEL_COLOURS = {"Scorecard (logistic)": BLUE, "Gradient boosting": ORANGE}
REFERENCE = "#9c9c9c"
GRID = "#e6e6e6"
TEXT = "#333333"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#b5b5b5",
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def _style(ax) -> None:
    """Light solid gridlines behind the data, no box around the plot."""
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def _dollars(value, _position=None) -> str:
    return f"-${-value:,.0f}" if value < 0 else f"${value:,.0f}"


def save(fig, folder: str | Path, name: str) -> Path:
    """Save a figure as a PNG in `folder` and return the path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def coefficient_chart(coefficients: pd.DataFrame):
    """Horizontal bars of the scorecard's coefficients, grouped by feature.

    `coefficients` has columns feature, bin, coefficient. Bars to the right
    mean riskier than the feature's reference bin; bars to the left mean safer.
    """
    labels = coefficients["feature"] + ": " + coefficients["bin"]
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(coefficients) + 1.2))
    ax.barh(labels, coefficients["coefficient"], color=BLUE, height=0.65)
    ax.axvline(0, color=REFERENCE, linewidth=1)
    ax.invert_yaxis()  # first row at the top, as in the table
    _style(ax)
    ax.grid(False, axis="y")
    ax.set_xlabel("Coefficient: change in log-odds of default against the reference bin")
    ax.set_title("Scorecard coefficients (right of zero = riskier)")
    return fig


def roc_chart(curves: dict):
    """ROC curve of each model.

    `curves` maps a model name to (false_positive_rate, true_positive_rate, auc).
    """
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1.5, label="Random guess (AUC 0.500)")
    for name, (false_positive_rate, true_positive_rate, auc) in curves.items():
        ax.plot(
            false_positive_rate,
            true_positive_rate,
            color=MODEL_COLOURS[name],
            linewidth=2,
            label=f"{name} (AUC {auc:.3f})",
        )
    _style(ax)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Share of good borrowers wrongly flagged")
    ax.set_ylabel("Share of defaulters caught")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right", frameon=False)
    return fig


def calibration_chart(tables: dict):
    """Predicted against actual default rate, one point per tenth of borrowers.

    `tables` maps a model name to the output of `evaluate.calibration_table`.
    Both axes are on a log scale because most borrowers have a PD of a few
    percent; on a plain scale nine of the ten points would sit in one corner.
    """
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    low, high = 0.003, 0.6
    ax.plot([low, high], [low, high], color=REFERENCE, linewidth=1.5, label="Perfect calibration")
    for name, table in tables.items():
        ax.plot(
            table["mean_predicted"],
            table["actual_rate"],
            color=MODEL_COLOURS[name],
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            label=name,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    ticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.minorticks_off()
    percent = FuncFormatter(lambda value, _: f"{value:.1%}" if value < 0.01 else f"{value:.0%}")
    ax.xaxis.set_major_formatter(percent)
    ax.yaxis.set_major_formatter(percent)
    _style(ax)  # after the log scale is set, so the grid follows the ticks above
    ax.set_xlabel("Average predicted probability of default (log scale)")
    ax.set_ylabel("Share that actually defaulted (log scale)")
    ax.set_title("Calibration on the test set")
    ax.legend(loc="upper left", frameon=False)
    return fig


def _draw_profit_curves(ax, curves: dict, break_even: float, best_in_legend: bool) -> None:
    """Shared drawing for the two profit charts: one line and one best-cutoff dot per model."""
    ax.axvline(break_even, color=REFERENCE, linewidth=1)
    for name, curve in curves.items():
        colour = MODEL_COLOURS[name]
        best = curve.loc[curve["profit_per_applicant"].idxmax()]
        label = name
        if best_in_legend:
            label = f"{name}: best cutoff {best['cutoff']:.0%}, {_dollars(best['profit_per_applicant'])}"
        ax.plot(curve["cutoff"], curve["profit_per_applicant"], color=colour, linewidth=2, label=label)
        ax.plot(
            best["cutoff"],
            best["profit_per_applicant"],
            marker="o",
            markersize=8,
            color=colour,
            markeredgecolor="white",
            markeredgewidth=2,
            linestyle="none",
        )
    _style(ax)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(FuncFormatter(_dollars))


def profit_chart(curves: dict, break_even: float, approve_all: float, x_max: float = 0.5):
    """Profit per applicant at each approval cutoff, with the best cutoff marked.

    `curves` maps a model name to the output of `profit.profit_curve`.
    `approve_all` is the profit per applicant from approving everyone.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axhline(approve_all, color=REFERENCE, linewidth=1)
    _draw_profit_curves(ax, curves, break_even, best_in_legend=True)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, None)
    ax.annotate(
        f"approve everyone: {_dollars(approve_all)}",
        (x_max, approve_all),
        textcoords="offset points",
        xytext=(-4, -14),
        ha="right",
        color="#6b6b6b",
    )
    ax.annotate(
        f"break-even PD {break_even:.1%}",
        (break_even, 0),
        textcoords="offset points",
        xytext=(6, 8),
        color="#6b6b6b",
    )
    ax.set_xlabel("Approval cutoff: approve if predicted probability of default is at or below")
    ax.set_ylabel("Profit per applicant")
    ax.set_title("Profit at each approval cutoff (validation set). Dots mark the best cutoff.")
    ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.08))
    return fig


def profit_sensitivity_chart(panels: dict, x_max: float = 0.5):
    """The profit chart repeated for several loss assumptions, side by side.

    `panels` maps a loss per bad loan to (curves, break_even), where `curves`
    is the same dictionary that `profit_chart` takes. All panels share one
    dollar axis so their heights can be compared.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.2), sharey=True)
    for ax, (loss_bad, (curves, break_even)) in zip(axes, panels.items()):
        ax.axhline(0, color=REFERENCE, linewidth=1)
        _draw_profit_curves(ax, curves, break_even, best_in_legend=False)
        ax.set_xlim(0, x_max)
        ax.set_title(f"Loss per bad loan {_dollars(loss_bad)}")
        ax.set_xlabel("Approval cutoff (predicted PD)")
    axes[0].set_ylabel("Profit per applicant")
    axes[-1].legend(loc="lower right", frameon=False)
    fig.suptitle(
        "Dots mark each model's best cutoff. The grey vertical line is the break-even PD.",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    return fig
