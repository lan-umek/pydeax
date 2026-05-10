"""Slack chart per DMU."""

from __future__ import annotations
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt

from ._style import apply_style, PALETTE


def plot_slack_chart(result, dmu: int = 0, ax=None, title: Optional[str] = None):
    """Bar plot of input/output slacks for one DMU (relative to its values)."""
    apply_style()
    if result.slacks_input is None or result.slacks_output is None:
        raise ValueError("Result has no slacks — pick a model that returns them.")
    sm = np.asarray(result.slacks_input[dmu], float)
    sp = np.asarray(result.slacks_output[dmu], float)
    in_names = result.input_names or [f"x{i+1}" for i in range(len(sm))]
    out_names = result.output_names or [f"y{r+1}" for r in range(len(sp))]
    name = (result.dmu_names or [f"DMU{i+1}" for i in range(result.n)])[dmu]

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.45
    pos_in = np.arange(len(sm))
    pos_out = np.arange(len(sp)) + len(sm) + 1
    ax.bar(pos_in, sm, width=width, color=PALETTE["inefficient"], label="input excess (s⁻)")
    ax.bar(pos_out, sp, width=width, color=PALETTE["frontier"], label="output shortfall (s⁺)")
    ax.set_xticks(np.concatenate([pos_in, pos_out]))
    ax.set_xticklabels(list(in_names) + list(out_names), rotation=45, ha="right")
    ax.set_ylabel("Slack (absolute)")
    ax.set_title(title or f"Slacks — {name}")
    ax.legend()
    return ax
