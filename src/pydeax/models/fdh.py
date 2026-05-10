"""
Free Disposal Hull (FDH) — Deprins, Simar & Tulkens (1984).

The FDH frontier drops the convexity assumption of DEA and uses the strong
disposal hull instead.  We solve it by enumeration: for DMU o, the
input-oriented FDH score is

    theta_o = min_{j: y_j >= y_o}  max_i  x_{ji} / x_{oi}

(and analogously for output orientation).
"""

from __future__ import annotations

from typing import Optional, Sequence
import numpy as np

from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def fdh(inputs, outputs, *, orientation: str = "input",
        dmu_names: Optional[Sequence[str]] = None,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        **_) -> DEAResult:
    """Free Disposal Hull efficiency."""
    X, Y = validate_io(inputs, outputs)
    n = X.shape[0]
    eff = np.zeros(n)
    lam = np.zeros((n, n))

    for o in range(n):
        if orientation == "input":
            dominant = np.all(Y >= Y[o] - 1e-12, axis=1)
            if not dominant.any():
                eff[o] = 1.0
                lam[o, o] = 1.0
                continue
            ratios = X[dominant] / np.where(X[o] == 0, np.nan, X[o])
            ratios = np.nan_to_num(ratios, nan=np.inf)
            scores = np.nanmax(ratios, axis=1)
            best_local = int(np.argmin(scores))
            eff[o] = float(scores[best_local])
            best_global = int(np.flatnonzero(dominant)[best_local])
            lam[o, best_global] = 1.0
        elif orientation == "output":
            dominated = np.all(X <= X[o] + 1e-12, axis=1)
            if not dominated.any():
                eff[o] = 1.0
                lam[o, o] = 1.0
                continue
            ratios = Y[dominated] / np.where(Y[o] == 0, np.nan, Y[o])
            ratios = np.nan_to_num(ratios, nan=0.0)
            scores = np.nanmin(ratios, axis=1)
            best_local = int(np.argmax(scores))
            eff[o] = float(scores[best_local])
            best_global = int(np.flatnonzero(dominated)[best_local])
            lam[o, best_global] = 1.0
        else:
            raise ValueError("orientation must be 'input' or 'output'")

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=eff,
        lambdas=lam,
        model="FDH",
        orientation=orientation,
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )


__all__ = ["fdh"]
