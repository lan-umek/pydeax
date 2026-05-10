"""2-D frontier plots (single input — single output, or two inputs)."""

from __future__ import annotations
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt

from ._style import apply_style, PALETTE


def plot_frontier_2d(result, inputs=None, outputs=None, mode: str = "auto",
                     ax=None, title: Optional[str] = None):
    """Plot the 2-D efficient frontier and DMU positions.

    Parameters
    ----------
    mode :
      - 'in_out'  : 1 input × 1 output  (uses output/input ratio frontier)
      - 'two_in'  : 2 inputs × 1 output  (input isoquant)
      - 'two_out' : 1 input × 2 outputs (output possibility frontier)
      - 'auto'    : pick from the data
    """
    apply_style()
    if inputs is None or outputs is None:
        # Reconstruct from result.targets if available is non-trivial; require user input.
        raise ValueError("Pass `inputs` and `outputs` arrays to plot_frontier_2d.")
    X = np.asarray(inputs, float); Y = np.asarray(outputs, float)
    if X.ndim == 1: X = X.reshape(-1, 1)
    if Y.ndim == 1: Y = Y.reshape(-1, 1)
    eff = np.asarray(result.efficiency, float)
    is_eff = np.abs(eff - 1.0) < 1e-6 if result.model not in ("DDF",) else (eff < 1e-6)

    if mode == "auto":
        mode = ("in_out" if X.shape[1] == 1 and Y.shape[1] == 1
                else "two_in" if X.shape[1] == 2 and Y.shape[1] == 1
                else "two_out" if X.shape[1] == 1 and Y.shape[1] == 2
                else None)
    if mode is None:
        raise ValueError("Cannot auto-detect 2-D plot mode for this data.")

    if ax is None:
        fig, ax = plt.subplots()

    if mode == "in_out":
        x = X[:, 0]; y = Y[:, 0]
        ax.scatter(x[~is_eff], y[~is_eff], color=PALETTE["inefficient"],
                   s=40, label="inefficient")
        ax.scatter(x[is_eff], y[is_eff], color=PALETTE["efficient"],
                   s=70, label="efficient", edgecolor="black", zorder=3)
        # CRS frontier passes through origin and best y/x point
        if is_eff.any():
            ratio = (y[is_eff] / x[is_eff]).max()
            xs = np.linspace(0, x.max() * 1.05, 50)
            ax.plot(xs, ratio * xs, color=PALETTE["frontier"], lw=1.5,
                    label="CRS frontier")
        ax.set_xlabel("Input"); ax.set_ylabel("Output")

    elif mode == "two_in":
        x1 = X[:, 0]; x2 = X[:, 1]; y = Y[:, 0]
        # Plot per unit of output
        nx1 = x1 / y; nx2 = x2 / y
        ax.scatter(nx1[~is_eff], nx2[~is_eff], color=PALETTE["inefficient"], s=40)
        ax.scatter(nx1[is_eff], nx2[is_eff], color=PALETTE["efficient"], s=70,
                   edgecolor="black", zorder=3)
        if is_eff.sum() >= 2:
            order = np.lexsort((nx2[is_eff], nx1[is_eff]))
            ax.plot(nx1[is_eff][order], nx2[is_eff][order],
                    color=PALETTE["frontier"], lw=1.5)
        ax.set_xlabel("x1 / y"); ax.set_ylabel("x2 / y")

    elif mode == "two_out":
        x = X[:, 0]; y1 = Y[:, 0]; y2 = Y[:, 1]
        ny1 = y1 / x; ny2 = y2 / x
        ax.scatter(ny1[~is_eff], ny2[~is_eff], color=PALETTE["inefficient"], s=40)
        ax.scatter(ny1[is_eff], ny2[is_eff], color=PALETTE["efficient"], s=70,
                   edgecolor="black", zorder=3)
        if is_eff.sum() >= 2:
            order = np.lexsort((-ny2[is_eff], -ny1[is_eff]))
            ax.plot(ny1[is_eff][order], ny2[is_eff][order],
                    color=PALETTE["frontier"], lw=1.5)
        ax.set_xlabel("y1 / x"); ax.set_ylabel("y2 / x")

    ax.set_title(title or f"Frontier — {result.model}")
    ax.legend(loc="best")
    return ax
