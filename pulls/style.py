"""Shared figure style: light surface, recessive grid, thin marks, two series colours."""

import matplotlib.pyplot as plt

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
ORANGE = "#f47230"


def use():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "font.size": 9, "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "lines.linewidth": 2, "figure.dpi": 110, "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def mmss(sec):
    return f"{int(sec // 60)}:{int(round(sec % 60)):02d}"
