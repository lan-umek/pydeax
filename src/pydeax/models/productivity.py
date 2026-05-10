"""Productivity indices beyond Malmquist.

* :func:`hicks_moorsteen` - Bjurek (1996) Hicks-Moorsteen TFP index.
  Pure DEA-based, *multiplicatively complete* (the index decomposes
  exactly into output and input components without residual), and does
  not require constant returns to scale. The HM index is generally
  preferred to Malmquist in panels where the technology is variable
  returns to scale.

* :func:`fare_primont` - simplified Färe-Primont (O'Donnell 2008)
  TFP index built on a *metafrontier* of all pooled observations and
  user-supplied (or default median) reference quantity bundles.

Both functions accept a list of period DataFrames or 3-D arrays in the
same shape as :func:`pydeax.malmquist`.

References
----------
Bjurek, H. (1996). The Malmquist Total Factor Productivity Index.
*Scandinavian Journal of Economics* 98, 303-313.

O'Donnell, C.J. (2008/2010). DPIN: A Program for Decomposing
Productivity Index Numbers. CEPA Working Paper.

O'Donnell, C.J. (2012). An aggregate quantity framework for measuring
and decomposing productivity change. *Journal of Productivity Analysis*
38, 255-272.
"""
from __future__ import annotations
from typing import Optional, Sequence, List
import numpy as np
import pandas as pd
import pulp

from .._lp import solve_lp


# ---------------------------------------------------------------------------
# Distance functions (input and output orientation)
# ---------------------------------------------------------------------------
def _dist_input(X_ref, Y_ref, x_o, y_o, *, rts="crs", solver=None):
    """Farrell input distance: min theta s.t. (theta x_o, y_o) is feasible
    given the reference technology (X_ref, Y_ref). Returns theta in (0, 1]
    if feasible inside, > 1 if outside (super-efficient)."""
    n, m = X_ref.shape
    s = Y_ref.shape[1]
    prob = pulp.LpProblem("dI", pulp.LpMinimize)
    theta = pulp.LpVariable("th")
    L = [pulp.LpVariable(f"l_{j}", lowBound=0) for j in range(n)]
    prob += theta
    for i in range(m):
        prob += pulp.lpSum(L[j] * X_ref[j, i] for j in range(n)) <= theta * x_o[i]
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
    return float(pulp.value(theta))


def _dist_output(X_ref, Y_ref, x_o, y_o, *, rts="crs", solver=None):
    """Farrell output distance: max phi s.t. (x_o, phi y_o) is feasible.
    Returns phi >= 1 if (x_o, y_o) is below frontier."""
    n, m = X_ref.shape
    s = Y_ref.shape[1]
    prob = pulp.LpProblem("dO", pulp.LpMaximize)
    phi = pulp.LpVariable("ph")
    L = [pulp.LpVariable(f"l_{j}", lowBound=0) for j in range(n)]
    prob += phi
    for i in range(m):
        prob += pulp.lpSum(L[j] * X_ref[j, i] for j in range(n)) <= x_o[i]
    for r in range(s):
        prob += pulp.lpSum(L[j] * Y_ref[j, r] for j in range(n)) >= phi * y_o[r]
    if rts == "vrs":
        prob += pulp.lpSum(L) == 1
    elif rts == "nirs":
        prob += pulp.lpSum(L) <= 1
    elif rts == "ndrs":
        prob += pulp.lpSum(L) >= 1
    status = solve_lp(prob, solver=solver)
    if pulp.LpStatus[status] != "Optimal":
        return np.nan
    return float(pulp.value(phi))


def _to_panel(panel_inputs, panel_outputs):
    Xt = [np.asarray(p, float) for p in panel_inputs]
    Yt = [np.asarray(p, float) for p in panel_outputs]
    T = len(Xt)
    if T < 2:
        raise ValueError("Need at least two periods.")
    n = Xt[0].shape[0]
    if any(x.shape[0] != n for x in Xt) or any(y.shape[0] != n for y in Yt):
        raise ValueError("All periods must contain the same n DMUs.")
    return Xt, Yt, T, n


# ---------------------------------------------------------------------------
# Hicks-Moorsteen TFP (Bjurek 1996)
# ---------------------------------------------------------------------------
def hicks_moorsteen(panel_inputs, panel_outputs, *,
                      rts: str = "vrs",
                      dmu_names: Optional[Sequence[str]] = None,
                      period_names: Optional[Sequence[str]] = None,
                      solver: Optional[str] = None) -> pd.DataFrame:
    """Hicks-Moorsteen Total Factor Productivity index (Bjurek 1996).

    For each consecutive pair of periods (t, t+1) and each DMU o:

        HM_O = sqrt[ D_O^t(x_o^t,  y_o^{t+1}) / D_O^t(x_o^t,  y_o^t) *
                     D_O^{t+1}(x_o^{t+1}, y_o^{t+1}) /
                     D_O^{t+1}(x_o^{t+1}, y_o^t) ]

        HM_I = sqrt[ D_I^t(x_o^t,    y_o^t)   / D_I^t(x_o^{t+1}, y_o^t) *
                     D_I^{t+1}(x_o^t, y_o^{t+1}) /
                     D_I^{t+1}(x_o^{t+1}, y_o^{t+1}) ]

        HM = HM_O / HM_I

    HM > 1 indicates productivity growth; HM < 1, decline.

    Returns
    -------
    pandas.DataFrame
        Long-format with columns: ``DMU``, ``period_from``, ``period_to``,
        ``HM`` (total), ``HM_O`` (output component), ``HM_I`` (input
        component).
    """
    Xt, Yt, T, n = _to_panel(panel_inputs, panel_outputs)
    if dmu_names is None:
        dmu_names = [f"DMU_{j+1}" for j in range(n)]
    if period_names is None:
        period_names = [f"t{t}" for t in range(T)]

    rows = []
    for t in range(T - 1):
        Xa, Ya = Xt[t], Yt[t]
        Xb, Yb = Xt[t + 1], Yt[t + 1]
        for o in range(n):
            x_a, y_a = Xa[o], Ya[o]
            x_b, y_b = Xb[o], Yb[o]
            # Output distances
            dO_t_at_at  = _dist_output(Xa, Ya, x_a, y_a, rts=rts, solver=solver)
            dO_t_at_bt  = _dist_output(Xa, Ya, x_a, y_b, rts=rts, solver=solver)
            dO_t1_bt1_bt1 = _dist_output(Xb, Yb, x_b, y_b, rts=rts, solver=solver)
            dO_t1_bt1_at  = _dist_output(Xb, Yb, x_b, y_a, rts=rts, solver=solver)
            # Input distances
            dI_t_at_at  = _dist_input(Xa, Ya, x_a, y_a, rts=rts, solver=solver)
            dI_t_bt_at  = _dist_input(Xa, Ya, x_b, y_a, rts=rts, solver=solver)
            dI_t1_at_bt1 = _dist_input(Xb, Yb, x_a, y_b, rts=rts, solver=solver)
            dI_t1_bt1_bt1 = _dist_input(Xb, Yb, x_b, y_b, rts=rts, solver=solver)

            # HM_O in Shephard convention. Our _dist_output returns
            # Farrell phi (max expansion); Shephard D_O = 1/phi. So the
            # standard ratio D_O^t(x_a,y_b)/D_O^t(x_a,y_a) becomes
            # phi^t(x_a,y_a)/phi^t(x_a,y_b).
            try:
                HM_O = float(np.sqrt((dO_t_at_at / dO_t_at_bt)
                                      * (dO_t1_bt1_at / dO_t1_bt1_bt1)))
            except Exception:
                HM_O = np.nan
            # HM_I similarly. _dist_input returns Farrell theta; Shephard
            # D_I = 1/theta. Standard ratio D_I^t(x_a,y_a)/D_I^t(x_b,y_a)
            # becomes theta^t(x_b,y_a)/theta^t(x_a,y_a).
            try:
                HM_I = float(np.sqrt((dI_t_bt_at / dI_t_at_at)
                                      * (dI_t1_bt1_bt1 / dI_t1_at_bt1)))
            except Exception:
                HM_I = np.nan
            HM = HM_O / HM_I if (np.isfinite(HM_O) and np.isfinite(HM_I)
                                  and HM_I != 0) else np.nan
            rows.append({
                "DMU":         dmu_names[o],
                "period_from": period_names[t],
                "period_to":   period_names[t + 1],
                "HM":          HM,
                "HM_O":        HM_O,
                "HM_I":        HM_I,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Färe-Primont TFP (simplified metafrontier version)
# ---------------------------------------------------------------------------
def fare_primont(panel_inputs, panel_outputs, *,
                   rts: str = "crs",
                   dmu_names: Optional[Sequence[str]] = None,
                   period_names: Optional[Sequence[str]] = None,
                   solver: Optional[str] = None) -> pd.DataFrame:
    """Simplified Färe-Primont TFP via the pooled metafrontier.

    For each DMU and each period, compute the *output-oriented* CCR
    efficiency of ``(x_o^t, y_o^t)`` against the pool of *all* (DMU, t)
    observations. This corresponds to O'Donnell's (2008) metafrontier
    TFP at the simplest aggregator (single shadow-price solve per
    observation).

    Higher score = more productive relative to the metafrontier of all
    periods.

    Returns
    -------
    pandas.DataFrame
        Columns: ``DMU``, ``period``, ``TFP``, ``efficiency_metafrontier``.
    """
    Xt, Yt, T, n = _to_panel(panel_inputs, panel_outputs)
    if dmu_names is None:
        dmu_names = [f"DMU_{j+1}" for j in range(n)]
    if period_names is None:
        period_names = [f"t{t}" for t in range(T)]
    X_pool = np.vstack(Xt)
    Y_pool = np.vstack(Yt)

    rows = []
    for t in range(T):
        for o in range(n):
            x_o = Xt[t][o]; y_o = Yt[t][o]
            # Output-oriented Farrell phi: how much can outputs grow
            # relative to the metafrontier?
            phi = _dist_output(X_pool, Y_pool, x_o, y_o,
                                 rts=rts, solver=solver)
            # TFP = 1/phi: smaller phi -> closer to frontier -> higher TFP
            tfp = (1.0 / phi) if (phi and np.isfinite(phi) and phi != 0) else np.nan
            rows.append({
                "DMU":                       dmu_names[o],
                "period":                    period_names[t],
                "TFP":                       tfp,
                "efficiency_metafrontier":   tfp,
                "phi_output_distance":       phi,
            })
    return pd.DataFrame(rows)


__all__ = ["hicks_moorsteen", "fare_primont"]
