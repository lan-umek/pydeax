"""Malmquist over time plots."""

from __future__ import annotations
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt

from ._style import apply_style, PALETTE


def plot_malmquist(mres, kind: str = "mi", ax=None, title: Optional[str] = None):
    """Heatmap or line plot for Malmquist results.

    kind : 'mi', 'ec', 'tc', 'pec', 'sec'
    """
    apply_style()
    arr = getattr(mres, kind)
    if arr is None:
        raise ValueError(f"Component {kind!r} not present.")
    n, T = arr.shape
    names = mres.dmu_names or [f"DMU{i+1}" for i in range(n)]
    periods = mres.period_names or [f"t{t+1}-t{t+2}" for t in range(T)]
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(5, T * 1.1), max(4, n * 0.25)))
    im = ax.imshow(arr, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.5)
    ax.set_xticks(np.arange(T)); ax.set_xticklabels(periods, rotation=45, ha="right")
    ax.set_yticks(np.arange(n)); ax.set_yticklabels(names, fontsize=7)
    ax.set_title(title or f"Malmquist {kind.upper()}")
    plt.colorbar(im, ax=ax, label=f"{kind.upper()} (1.0 = no change)")
    return ax
