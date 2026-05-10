"""Robustness probes — jackknife and variable-importance."""

from __future__ import annotations
from typing import Callable, Optional, Sequence
import numpy as np
import pandas as pd

from ..models.radial import ccr


def jackknife(inputs, outputs, *, model_fn: Callable = ccr,
              orientation: str = "input",
              dmu_names: Optional[Sequence[str]] = None,
              **model_kwargs) -> pd.DataFrame:
    """Leave-one-out jackknife.

    For each DMU `o`, remove it, recompute efficiency for all *other*
    DMUs, and report each DMU's mean & maximum sensitivity to the
    removal.

    Returns a DataFrame indexed by DMU with columns
    ``[mean_abs_change, max_abs_change, n_changed_5pct]``.
    """
    X = np.asarray(inputs, float); Y = np.asarray(outputs, float)
    n = X.shape[0]
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]

    base = np.asarray(
        model_fn(X, Y, orientation=orientation, dmu_names=names,
                 **model_kwargs).efficiency, float)
    changes = np.zeros((n, n))
    for o in range(n):
        keep = np.array([i for i in range(n) if i != o])
        sub = model_fn(X[keep], Y[keep], orientation=orientation,
                       dmu_names=[names[i] for i in keep], **model_kwargs)
        sub_eff = np.asarray(sub.efficiency, float)
        # diff vector aligned to original index
        diff = np.zeros(n)
        diff[keep] = sub_eff - base[keep]
        diff[o] = np.nan
        changes[o] = diff

    abs_changes = np.abs(changes)
    rows = []
    for k in range(n):
        col = abs_changes[:, k]   # how DMU k's eff changes when other o is removed
        col = col[np.isfinite(col)]
        rows.append({
            "DMU": names[k],
            "mean_abs_change": float(col.mean()) if len(col) else np.nan,
            "max_abs_change": float(col.max()) if len(col) else np.nan,
            "n_changed_5pct": int(np.sum(col > 0.05)),
        })
    df = pd.DataFrame(rows).set_index("DMU")
    df.attrs["base_efficiency"] = base
    df.attrs["changes_matrix"] = changes
    return df


def variable_importance(inputs, outputs, *, input_names=None, output_names=None,
                         model_fn: Callable = ccr,
                         orientation: str = "input",
                         dmu_names: Optional[Sequence[str]] = None,
                         **model_kwargs) -> pd.DataFrame:
    """Drop one input or one output at a time and measure how much the
    average efficiency moves.  A large absolute change means the variable
    "discriminates" — efficient DMUs depended on it.

    Returns a DataFrame indexed by variable with columns
    ``[role, delta_mean_eff, mean_eff_full, mean_eff_reduced, n_efficient_full,
       n_efficient_reduced]``.
    """
    X = np.asarray(inputs, float); Y = np.asarray(outputs, float)
    in_names = (list(input_names) if input_names is not None
                else [f"x{i+1}" for i in range(X.shape[1])])
    out_names = (list(output_names) if output_names is not None
                 else [f"y{i+1}" for i in range(Y.shape[1])])
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(X.shape[0])]

    full = np.asarray(model_fn(X, Y, orientation=orientation,
                               dmu_names=names, **model_kwargs).efficiency, float)
    rows = []
    for i in range(X.shape[1]):
        if X.shape[1] == 1:  # cannot drop the only input
            continue
        keep = np.array([j for j in range(X.shape[1]) if j != i])
        sub = model_fn(X[:, keep], Y, orientation=orientation,
                       dmu_names=names, **model_kwargs).efficiency
        rows.append({
            "variable": in_names[i],
            "role": "input",
            "delta_mean_eff": float(np.nanmean(sub) - np.nanmean(full)),
            "mean_eff_full": float(np.nanmean(full)),
            "mean_eff_reduced": float(np.nanmean(sub)),
            "n_efficient_full": int(np.sum(np.abs(full - 1) < 1e-6)),
            "n_efficient_reduced": int(np.sum(np.abs(sub - 1) < 1e-6)),
        })
    for r in range(Y.shape[1]):
        if Y.shape[1] == 1:
            continue
        keep = np.array([j for j in range(Y.shape[1]) if j != r])
        sub = model_fn(X, Y[:, keep], orientation=orientation,
                       dmu_names=names, **model_kwargs).efficiency
        rows.append({
            "variable": out_names[r],
            "role": "output",
            "delta_mean_eff": float(np.nanmean(sub) - np.nanmean(full)),
            "mean_eff_full": float(np.nanmean(full)),
            "mean_eff_reduced": float(np.nanmean(sub)),
            "n_efficient_full": int(np.sum(np.abs(full - 1) < 1e-6)),
            "n_efficient_reduced": int(np.sum(np.abs(sub - 1) < 1e-6)),
        })
    return pd.DataFrame(rows).set_index("variable")


__all__ = ["jackknife", "variable_importance"]
