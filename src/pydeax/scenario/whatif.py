"""What-if and Monte-Carlo perturbation around a DEA model."""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Callable
import numpy as np
import pandas as pd

from ..models.radial import ccr


def what_if(inputs, outputs, *, perturb_inputs: Optional[Dict[int, float]] = None,
             perturb_outputs: Optional[Dict[int, float]] = None,
             model_fn: Callable = ccr, orientation: str = "input",
             dmu_names: Optional[Sequence[str]] = None,
             input_names: Optional[Sequence[str]] = None,
             output_names: Optional[Sequence[str]] = None,
             **model_kwargs) -> pd.DataFrame:
    """Apply multiplicative perturbations and return baseline + new efficiency.

    perturb_inputs / perturb_outputs : dict {col_index: factor}
        E.g. ``{0: 1.10}`` multiplies the first input by 1.10 (10 % more).
    """
    X = np.asarray(inputs, float).copy()
    Y = np.asarray(outputs, float).copy()
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(X.shape[0])]
    base = np.asarray(model_fn(X, Y, orientation=orientation,
                                 dmu_names=names, **model_kwargs).efficiency, float)
    Xp = X.copy(); Yp = Y.copy()
    for i, f in (perturb_inputs or {}).items():
        Xp[:, i] *= f
    for r, f in (perturb_outputs or {}).items():
        Yp[:, r] *= f
    new = np.asarray(model_fn(Xp, Yp, orientation=orientation,
                                dmu_names=names, **model_kwargs).efficiency, float)
    out = pd.DataFrame({
        "efficiency_baseline": base,
        "efficiency_scenario": new,
        "delta": new - base,
        "delta_pct": 100 * (new - base) / np.where(base == 0, np.nan, base),
    }, index=names)
    out.attrs["perturb_inputs"]  = perturb_inputs or {}
    out.attrs["perturb_outputs"] = perturb_outputs or {}
    return out


def monte_carlo(inputs, outputs, *, B: int = 200, sigma_pct: float = 5.0,
                 model_fn: Callable = ccr, orientation: str = "input",
                 random_state: Optional[int] = None,
                 dmu_names: Optional[Sequence[str]] = None,
                 **model_kwargs) -> pd.DataFrame:
    """Inject log-normal multiplicative noise of size sigma_pct percent into
    every input and output, recompute B times, and return distribution
    statistics for each DMU.

    Returns columns ``[mean, sd, p05, p50, p95]``.
    """
    X = np.asarray(inputs, float); Y = np.asarray(outputs, float)
    n = X.shape[0]
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]
    rng = np.random.default_rng(random_state)
    sigma = sigma_pct / 100.0
    boot = np.zeros((B, n))
    for b in range(B):
        Xn = X * np.exp(rng.normal(0, sigma, size=X.shape))
        Yn = Y * np.exp(rng.normal(0, sigma, size=Y.shape))
        eff = np.asarray(model_fn(Xn, Yn, orientation=orientation,
                                    dmu_names=names, **model_kwargs).efficiency, float)
        boot[b] = eff
    return pd.DataFrame({
        "mean": boot.mean(axis=0),
        "sd":   boot.std(axis=0, ddof=1),
        "p05":  np.quantile(boot, 0.05, axis=0),
        "p50":  np.quantile(boot, 0.50, axis=0),
        "p95":  np.quantile(boot, 0.95, axis=0),
    }, index=names)


__all__ = ["what_if", "monte_carlo"]
