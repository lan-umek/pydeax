"""Reference-set / peer graphs."""

from __future__ import annotations
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from ._style import apply_style, PALETTE


def plot_reference_set(result, ax=None, max_dmus: int = 30,
                       title: Optional[str] = None):
    """Heatmap of lambda matrix (rows=DMUs, cols=peers)."""
    apply_style()
    if result.lambdas is None:
        raise ValueError("Result has no lambdas — pick a model that returns them.")
    L = np.asarray(result.lambdas, float)
    n = L.shape[0]
    names = result.dmu_names or [f"DMU{i+1}" for i in range(n)]
    if n > max_dmus:
        # sort by efficiency, take the bottom (most-improvable)
        order = np.argsort(result.efficiency)[:max_dmus]
        L = L[order]; names = [names[i] for i in order]
        col_names = result.dmu_names or [f"DMU{i+1}" for i in range(L.shape[1])]
    else:
        col_names = result.dmu_names or [f"DMU{i+1}" for i in range(n)]

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, L.shape[1] * 0.25),
                                         max(4, L.shape[0] * 0.25)))
    im = ax.imshow(L, aspect="auto", cmap="YlGnBu", vmin=0)
    ax.set_xticks(np.arange(L.shape[1]))
    ax.set_xticklabels(col_names, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(L.shape[0]))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_title(title or "Reference set (λ matrix)")
    plt.colorbar(im, ax=ax, label="λ weight")
    return ax
