"""Imprecise / interval DEA (IDEA) - Cooper, Park & Yu (1999, 2001).

When inputs and/or outputs are only known as intervals
``[x^L, x^U]`` and ``[y^L, y^U]`` instead of point values, classical
DEA is undefined. IDEA gives each DMU a *range* of possible efficiency
scores by considering best- and worst-case bounds.

For DMU o (input orientation):

* Best case (optimistic, lower-bound on theta):
  use the smallest possible o-inputs (``x_o^L``), the largest possible
  o-outputs (``y_o^U``), and the largest possible peer inputs
  (``x_j^U``), smallest peer outputs (``y_j^L``). Peers look "worse",
  so DMU o looks "best".

* Worst case (pessimistic, upper bound on theta):
  opposite - peers look "best", so DMU o looks "worst".

Returns interval ``[theta_L, theta_U]`` for every DMU.

References
----------
Cooper, W.W., Park, K.S. & Yu, G. (1999). IDEA and AR-IDEA: Models for
dealing with imprecise data in DEA. *Management Science* 45, 597-607.

Cooper, W.W., Park, K.S. & Yu, G. (2001). An illustrative application
of IDEA to a Korean mobile telecommunication company. *Operations
Research* 49, 807-820.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any
import numpy as np
import pulp

from .._lp import solve_lp
from .._utils import _as_2d


def _ccr_input_eff(X_ref, Y_ref, x_o, y_o, *, rts="crs", solver=None):
    """Standard CCR/BCC input-oriented efficiency for a single DMU
    against a custom reference set."""
    n, m = X_ref.shape
    s = Y_ref.shape[1]
    prob = pulp.LpProblem("eff", pulp.LpMinimize)
    th = pulp.LpVariable("th")
    L = [pulp.LpVariable(f"L_{j}", lowBound=0) for j in range(n)]
    prob += th
    for i in range(m):
        prob += pulp.lpSum(L[j] * X_ref[j, i] for j in range(n)) <= th * x_o[i]
    for r in range(s):
        prob += pulp.lpSum(L[j] * Y_ref[j, r] for j in range(n)) >= y_o[r]
    if rts == "vrs":
        prob += pulp.lpSum(L) == 1
    elif rts == "nirs":
        prob += pulp.lpSum(L) <= 1
    elif rts == "ndrs":
        prob += pulp.lpSum(L) >= 1
    status = solve_lp(prob, solver=solver)
    if pulp.LpStatus[status] != "Optimal":
        return np.nan
    return float(pulp.value(th))


def imprecise_dea(inputs_low, inputs_high, outputs_low, outputs_high, *,
                    rts: str = "crs",
                    orientation: str = "input",
                    dmu_names: Optional[Sequence[str]] = None,
                    solver: Optional[str] = None
                    ) -> Dict[str, Any]:
    """Cooper-Park-Yu interval DEA.

    Parameters
    ----------
    inputs_low, inputs_high : array-like, n x m
        Lower and upper bounds on each input. For point-valued inputs,
        pass the same matrix twice.
    outputs_low, outputs_high : array-like, n x s
        Lower and upper bounds on each output.
    rts : {'crs', 'vrs', 'nirs', 'ndrs'}
    orientation : {'input', 'output'}

    Returns
    -------
    dict
        ``efficiency_low``  - n-vector of best-case (optimistic) eff
        ``efficiency_high`` - n-vector of worst-case (pessimistic) eff
        ``efficiency_mid``  - midpoint (low + high) / 2
        ``efficiency_range`` - high - low
    """
    XL = _as_2d(inputs_low, "inputs_low").astype(float)
    XU = _as_2d(inputs_high, "inputs_high").astype(float)
    YL = _as_2d(outputs_low, "outputs_low").astype(float)
    YU = _as_2d(outputs_high, "outputs_high").astype(float)
    n, m = XL.shape
    s = YL.shape[1]
    if not (XL.shape == XU.shape == (n, m)):
        raise ValueError("inputs_low and inputs_high must have shape (n, m).")
    if not (YL.shape == YU.shape == (n, s)):
        raise ValueError("outputs_low and outputs_high must have shape (n, s).")
    if (XL > XU + 1e-9).any() or (YL > YU + 1e-9).any():
        raise ValueError("low bound must be <= high bound element-wise.")

    if orientation not in ("input", "output"):
        raise ValueError("orientation must be 'input' or 'output'.")

    eff_lo = np.zeros(n)
    eff_hi = np.zeros(n)

    for o in range(n):
        # ----- WORST case for DMU o: smallest theta -----
        # DMU o uses unfavorable bounds (large x, small y). Peers use
        # favorable bounds (small x, large y) to look as productive as
        # possible -> DMU o ends up looking the worst.
        Xref_worst = XL.copy(); Xref_worst[o] = XU[o]
        Yref_worst = YU.copy(); Yref_worst[o] = YL[o]
        if orientation == "input":
            eff_lo[o] = _ccr_input_eff(Xref_worst, Yref_worst,
                                          XU[o], YL[o], rts=rts, solver=solver)
        else:
            from .radial import bcc, ccr as _ccr
            fn = bcc if rts == "vrs" else _ccr
            res = fn(Xref_worst, Yref_worst, orientation="output")
            eff_lo[o] = res.efficiency[o]

        # ----- BEST case for DMU o: largest theta -----
        # DMU o uses favorable bounds (small x, large y). Peers use
        # unfavorable bounds (large x, small y) to look as wasteful as
        # possible -> DMU o ends up looking the best.
        Xref_best = XU.copy(); Xref_best[o] = XL[o]
        Yref_best = YL.copy(); Yref_best[o] = YU[o]
        if orientation == "input":
            eff_hi[o] = _ccr_input_eff(Xref_best, Yref_best,
                                          XL[o], YU[o], rts=rts, solver=solver)
        else:
            from .radial import bcc, ccr as _ccr
            fn = bcc if rts == "vrs" else _ccr
            res = fn(Xref_best, Yref_best, orientation="output")
            eff_hi[o] = res.efficiency[o]

    return {
        "efficiency_low":     eff_lo,
        "efficiency_high":    eff_hi,
        "efficiency_mid":     0.5 * (eff_lo + eff_hi),
        "efficiency_range":   eff_hi - eff_lo,
        "rts":                rts,
        "orientation":        orientation,
        "dmu_names":          (list(dmu_names) if dmu_names is not None
                                else [f"DMU_{j+1}" for j in range(n)]),
    }


__all__ = ["imprecise_dea"]
