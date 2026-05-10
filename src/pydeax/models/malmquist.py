"""
Malmquist productivity index — Färe, Grosskopf, Lindgren & Roos (1992/1994).

For each consecutive pair of periods (t, t+1) we compute four distance
function values per DMU:

    D^t(x_t, y_t),  D^t(x_{t+1}, y_{t+1}),
    D^{t+1}(x_t, y_t),  D^{t+1}(x_{t+1}, y_{t+1})

then

    MI = sqrt( D^t(x_{t+1},y_{t+1}) / D^t(x_t,y_t)
              * D^{t+1}(x_{t+1},y_{t+1}) / D^{t+1}(x_t,y_t) )

    EC = D^{t+1}(x_{t+1},y_{t+1}) / D^t(x_t,y_t)
    TC = MI / EC

Under VRS we additionally decompose EC = PEC * SEC.

We work with input-oriented distance functions; CRS is the standard
recommendation (Ray & Desli 1997 caveat).
"""

from __future__ import annotations
from typing import Optional, Sequence, List
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import MalmquistResult


def _dist_input(X_ref, Y_ref, x_o, y_o, rts="crs", solver=None):
    """Input distance: solves min theta s.t. (X_ref, Y_ref) envelopes (theta x_o, y_o)."""
    n = X_ref.shape[0]
    m = X_ref.shape[1]
    s = Y_ref.shape[1]
    prob = pulp.LpProblem("dist", pulp.LpMinimize)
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


def malmquist(panel_inputs, panel_outputs, *,
              dmu_names: Optional[Sequence[str]] = None,
              period_names: Optional[Sequence[str]] = None,
              vrs_decomposition: bool = True,
              solver: Optional[str] = None) -> MalmquistResult:
    """Malmquist productivity index across consecutive periods.

    Parameters
    ----------
    panel_inputs / panel_outputs : list[np.ndarray] or 3-D array (T, n, m/s)
        Input/output matrices for each period.  All periods must contain the
        same n DMUs in the same order.
    """
    Xt = [np.asarray(p, float) for p in panel_inputs]
    Yt = [np.asarray(p, float) for p in panel_outputs]
    T = len(Xt)
    if T < 2:
        raise ValueError("Need at least two periods.")
    n = Xt[0].shape[0]
    if any(x.shape[0] != n for x in Xt) or any(y.shape[0] != n for y in Yt):
        raise ValueError("All periods must contain the same number of DMUs.")

    mi  = np.zeros((n, T - 1))
    ec  = np.zeros((n, T - 1))
    tc  = np.zeros((n, T - 1))
    pec = np.zeros((n, T - 1)) if vrs_decomposition else None
    sec = np.zeros((n, T - 1)) if vrs_decomposition else None

    for t in range(T - 1):
        Xa, Ya = Xt[t], Yt[t]
        Xb, Yb = Xt[t + 1], Yt[t + 1]
        for o in range(n):
            d_aa = _dist_input(Xa, Ya, Xa[o], Ya[o], "crs", solver)
            d_bb = _dist_input(Xb, Yb, Xb[o], Yb[o], "crs", solver)
            d_ab = _dist_input(Xa, Ya, Xb[o], Yb[o], "crs", solver)
            d_ba = _dist_input(Xb, Yb, Xa[o], Ya[o], "crs", solver)
            with np.errstate(divide="ignore", invalid="ignore"):
                ec[o, t] = d_bb / d_aa if d_aa else np.nan
                m_t = d_ab / d_aa if d_aa else np.nan
                m_tp1 = d_bb / d_ba if d_ba else np.nan
                mi[o, t] = float(np.sqrt(m_t * m_tp1))
                tc[o, t] = mi[o, t] / ec[o, t] if ec[o, t] else np.nan
            if vrs_decomposition:
                d_aa_v = _dist_input(Xa, Ya, Xa[o], Ya[o], "vrs", solver)
                d_bb_v = _dist_input(Xb, Yb, Xb[o], Yb[o], "vrs", solver)
                pec[o, t] = d_bb_v / d_aa_v if d_aa_v else np.nan
                sec[o, t] = ec[o, t] / pec[o, t] if pec[o, t] else np.nan

    return MalmquistResult(mi=mi, ec=ec, tc=tc, pec=pec, sec=sec,
                           dmu_names=list(dmu_names) if dmu_names else None,
                           period_names=list(period_names) if period_names else None)


__all__ = ["malmquist"]
