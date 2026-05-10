"""Efficiency bar / box plots."""

from __future__ import annotations
from typing import Optional, List, Sequence
import numpy as np
import matplotlib.pyplot as plt

from ._style import apply_style, PALETTE


def plot_efficiency_bar(result, ax=None, sort: bool = True, threshold: float = 1.0,
                        title: Optional[str] = None):
    """Horizontal bar chart of efficiency scores, coloured efficient vs inefficient."""
    apply_style()
    eff = np.asarray(result.efficiency, float)
    names = result.dmu_names or [f"DMU{i+1}" for i in range(len(eff))]
    if sort:
        order = np.argsort(eff)
    else:
        order = np.arange(len(eff))
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, max(3, len(eff) * 0.25)))
    colors = [PALETTE["efficient"] if abs(eff[i] - threshold) < 1e-6 or eff[i] >= threshold
              else PALETTE["inefficient"] for i in order]
    ax.barh(np.arange(len(eff)), eff[order], color=colors, edgecolor="white")
    ax.set_yticks(np.arange(len(eff)))
    ax.set_yticklabels([names[i] for i in order], fontsize=8)
    ax.axvline(threshold, color=PALETTE["frontier"], linestyle="--", lw=1)
    ax.set_xlabel("Efficiency score")
    ax.set_title(title or f"Efficiency — {result.model}")
    return ax


def plot_efficiency_box(results: List, labels: Optional[Sequence[str]] = None, ax=None,
                        title: Optional[str] = None):
    """Box-plot of efficiency distributions for several models / scenarios."""
    apply_style()
    data = [np.asarray(r.efficiency, float) for r in results]
    labels = list(labels) if labels else [r.model for r in results]
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4, len(data) * 1.2), 5))
    bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.5)
    for patch in bp["boxes"]:
        patch.set_facecolor(PALETTE["fill"])
        patch.set_edgecolor(PALETTE["frontier"])
    for med in bp["medians"]:
        med.set_color(PALETTE["highlight"]); med.set_lw(2)
    ax.set_ylabel("Efficiency")
    ax.set_title(title or "Efficiency distribution")
    return ax
