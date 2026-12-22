"""Единый стиль графиков: белый фон, тонкие линии, цвет закреплён за сущностью."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import FIGURES

INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, VIOLET, MAGENTA, RED, GRAY = (
    "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#ec4647", "#9a9a9a")

# цвет закреплён за моделью и не меняется от рисунка к рисунку
MODEL_COLOR = {
    "Среднее": "#c4c4c4", "Последнее лаб. значение": GRAY, "Ridge": AQUA,
    "GBM": BLUE, "LSTM": ORANGE, "TCN": VIOLET, "PatchTST": MAGENTA,
}


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.edgecolor": MUTE, "axes.labelcolor": INK, "axes.titlesize": 10.5,
        "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "axes.axisbelow": True, "xtick.color": MUTE, "ytick.color": MUTE,
        "text.color": INK, "legend.frameon": False, "lines.linewidth": 1.4,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA, VIOLET]),
    })


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def label_end(ax, x, y, text, color, dx=0, dy=0, **kw):
    """Прямая подпись у конца линии (вместо легенды)."""
    kw.setdefault("fontsize", 9)
    ax.annotate(text, (x, y), xytext=(4 + dx, dy), textcoords="offset points",
                color=color, va="center", **kw)
