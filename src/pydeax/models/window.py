"""
Window analysis (Charnes, Clark, Cooper & Golany 1985).

Treats a moving window of consecutive periods as a single "pooled" set of
DMUs and runs the chosen radial DEA model.  The same DMU appears multiple
times across overlapping windows, allowing study of stability of efficiency.
"""

from __future__ import annotations
from typing import Optional, Sequence, List
import numpy as np
import pandas as pd

from .radial import ccr, bcc


def window_analysis(panel_inputs, panel_outputs, *, window: int = 3,
                    model: str = "ccr", orientation: str = "input",
                    dmu_names: Optional[Sequence[str]] = None,
                    period_names: Optional[Sequence[str]] = None,
                    solver: Optional[str] = None) -> pd.DataFrame:
    """Run a sliding-window DEA across periods.

    Returns a long-format DataFrame with columns
    ``[DMU, period, window, efficiency]``.
    """
    Xt = [np.asarray(p, float) for p in panel_inputs]
    Yt = [np.asarray(p, float) for p in panel_outputs]
    T = len(Xt)
    n = Xt[0].shape[0]
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]
    periods = list(period_names) if period_names else [f"t{t+1}" for t in range(T)]
    if window < 2 or window > T:
        raise ValueError("window must be between 2 and T")

    fn = ccr if model == "ccr" else bcc
    rows = []
    for w_start in range(T - window + 1):
        w_end = w_start + window
        # stack DMUs as (window * n) by m
        X = np.vstack([Xt[t] for t in range(w_start, w_end)])
        Y = np.vstack([Yt[t] for t in range(w_start, w_end)])
        res = fn(X, Y, orientation=orientation, solver=solver)
        for t in range(w_start, w_end):
            offset = (t - w_start) * n
            for i in range(n):
                rows.append({
                    "DMU": names[i], "period": periods[t],
                    "window": f"W{w_start+1}-{w_end}",
                    "efficiency": res.efficiency[offset + i],
                })
    return pd.DataFrame(rows)


__all__ = ["window_analysis"]
