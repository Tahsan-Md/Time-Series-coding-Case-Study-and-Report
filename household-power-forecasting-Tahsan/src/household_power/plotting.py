"""
Plotting helpers shared by the pipeline and the notebooks.

A single consistent style is applied (readable font sizes for a report,
light grid, a fixed colour per model) so every figure in the report looks
like part of the same piece of work. Every figure is saved at 200 dpi.
"""

from __future__ import annotations

import sys

import matplotlib

# Headless backend for scripts/CI; notebooks keep their inline backend.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

# Colour-blind-checked categorical palette, assigned in a fixed order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACTUAL_COLOR = "#191919"
MUTED = "#9c9c9c"

# Fixed colour per model, so a model keeps its colour in every figure.
MODEL_COLORS = {
    "mean": PALETTE[0], "naive": PALETTE[1], "seasonal_naive_daily": PALETTE[2],
    "seasonal_naive_weekly": PALETTE[3], "drift": PALETTE[4],
    "sarima": PALETTE[0], "sarimax_calendar": PALETTE[6],
    "sarimax_conditional": PALETTE[4],
    "feature_model": PALETTE[1], "feature_model_conditional": PALETTE[7],
    "foundation_model": PALETTE[5], "foundation_model_calendar": PALETTE[3],
    "foundation_model_conditional": PALETTE[7],
}


def set_style():
    """Apply the project-wide matplotlib style."""
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.3,
        "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.6,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    })


set_style()


def save(fig, name: str):
    """Save a figure to outputs/figures/<name>.png and close it."""
    config.ensure_dirs()
    path = config.FIGURE_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def color_for(model: str, i: int = 0) -> str:
    return MODEL_COLORS.get(model, PALETTE[i % len(PALETTE)])


def plot_forecast_panel(ax, history: pd.Series, forecasts: pd.DataFrame,
                        models: list[str], title: str, history_hours: int = 72,
                        intervals: dict | None = None):
    """
    Draw actual values (black) plus the chosen model forecasts on one axis.

    ``intervals`` optionally maps model name -> (lower, upper) series that
    are shaded as prediction intervals.
    """
    hist = history.iloc[-history_hours:]
    ax.plot(hist.index, hist.values, color=MUTED, lw=1.2, label="Training data")
    ax.plot(forecasts.index, forecasts["actual"], color=ACTUAL_COLOR, lw=1.8,
            label="Actual (test)")
    for i, m in enumerate(models):
        c = color_for(m, i)
        # Drift is almost identical to naive here, so draw it dashed to keep
        # both visible.
        ls = "--" if m == "drift" else "-"
        ax.plot(forecasts.index, forecasts[m], color=c, lw=1.4, ls=ls, label=m)
        if intervals and m in intervals:
            lo, hi = intervals[m]
            ax.fill_between(forecasts.index, lo, hi, color=c, alpha=0.15, lw=0,
                            label=f"{m} 95% interval")
    # Mark each forecast origin (midnight) with a faint vertical line.
    for t0 in forecasts.index[::config.HORIZON]:
        ax.axvline(t0, color=MUTED, lw=0.5, ls=":", alpha=0.7)
    ax.axvline(forecasts.index[0], color=ACTUAL_COLOR, lw=0.8, ls="--")
    ax.set_title(title)
    ax.set_ylabel("Global active power (kW)")
    ax.legend(loc="upper left", ncol=3, frameon=False)
