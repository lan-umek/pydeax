"""Simple node-and-edge diagram for a network DEA system."""

from __future__ import annotations
from typing import List, Dict, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from ._style import apply_style, PALETTE


def plot_network_diagram(stages: List[Dict], ax=None, title: Optional[str] = None):
    """Schematic of the K-stage system used in :func:`pydeax.network_sbm`."""
    apply_style()
    K = len(stages)
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, K * 2.5), 4))
    ax.set_xlim(-1, K); ax.set_ylim(-1, 1.5); ax.axis("off")

    for k in range(K):
        ax.add_patch(mpatches.FancyBboxPatch((k - 0.4, 0), 0.8, 0.6,
                                              boxstyle="round,pad=0.04",
                                              facecolor=PALETTE["fill"],
                                              edgecolor=PALETTE["frontier"],
                                              lw=1.2))
        ax.text(k, 0.3, f"Stage {k+1}", ha="center", va="center",
                fontsize=10, weight="bold")
        if stages[k].get("X") is not None:
            ax.annotate("", xy=(k, 0.6), xytext=(k, 1.2),
                        arrowprops=dict(arrowstyle="->", color=PALETTE["inefficient"]))
            ax.text(k, 1.25, "X", ha="center", color=PALETTE["inefficient"], fontsize=10)
        if stages[k].get("Y") is not None:
            ax.annotate("", xy=(k, -0.4), xytext=(k, 0.0),
                        arrowprops=dict(arrowstyle="->", color=PALETTE["efficient"]))
            ax.text(k, -0.6, "Y", ha="center", color=PALETTE["efficient"], fontsize=10)
        for to_stage in (stages[k].get("out_links") or {}).keys():
            ax.annotate("", xy=(to_stage - 0.4, 0.3), xytext=(k + 0.4, 0.3),
                        arrowprops=dict(arrowstyle="->", color=PALETTE["frontier"], lw=1.2))
            ax.text((k + to_stage) / 2, 0.45, "Z", ha="center",
                    color=PALETTE["frontier"], fontsize=9)
    ax.set_title(title or "Network structure")
    return ax
