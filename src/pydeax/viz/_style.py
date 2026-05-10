"""Shared visual style for pydeax plots."""

import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE = {
    "frontier":   "#0E4D64",
    "efficient":  "#2E933C",
    "inefficient":"#C44536",
    "neutral":    "#6C757D",
    "highlight":  "#E0A458",
    "fill":       "#A4C5C6",
}


def apply_style():
    mpl.rcParams.update({
        "figure.figsize": (8, 5),
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.family": "DejaVu Sans",
        "legend.frameon": False,
    })
