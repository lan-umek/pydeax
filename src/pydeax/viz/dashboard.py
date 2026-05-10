"""Compact 2x2 summary dashboard."""

from __future__ import annotations
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt

from ._style import apply_style, PALETTE
from .efficiency import plot_efficiency_bar
from .reference_set import plot_reference_set
from .slacks import plot_slack_chart


def dashboard(result, X=None, Y=None, focus_dmu: int = 0, title: Optional[str] = None):
    """Single-figure summary dashboard for a DEA result."""
    apply_style()
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    plot_efficiency_bar(result, ax=ax1)

    ax2 = fig.add_subplot(gs[0, 1])
    eff = np.asarray(result.efficiency, float)
    ax2.hist(eff, bins=15, color=PALETTE["fill"], edgecolor=PALETTE["frontier"])
    ax2.axvline(eff.mean(), color=PALETTE["highlight"], lw=2,
                label=f"mean = {eff.mean():.3f}")
    ax2.set_xlabel("Efficiency"); ax2.set_ylabel("Count")
    ax2.set_title("Distribution"); ax2.legend()

    ax3 = fig.add_subplot(gs[1, 0])
    if result.lambdas is not None:
        plot_reference_set(result, ax=ax3, max_dmus=20)
    else:
        ax3.text(0.5, 0.5, "(no λ available)", ha="center", va="center")
        ax3.axis("off")

    ax4 = fig.add_subplot(gs[1, 1])
    if result.slacks_input is not None and result.slacks_output is not None:
        plot_slack_chart(result, dmu=focus_dmu, ax=ax4)
    else:
        ax4.text(0.5, 0.5, "(no slacks available)", ha="center", va="center")
        ax4.axis("off")

    fig.suptitle(title or f"DEA dashboard — {result.model}", fontsize=13, weight="bold")
    return fig
