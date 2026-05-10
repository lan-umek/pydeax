"""
Dynamic DEA — Tone & Tsutsui (2010), input-oriented radial form.

Each DMU has, for each period, regular inputs X_t, regular outputs Y_t, and
a single (possibly multi-dimensional) carry-over Z_t (good or bad).

We solve a single LP per DMU that envelopes all periods at once, sharing a
single intensity vector lambda^t per period and connecting them via the
carry-over equality

    sum_j lambda^{t}_j Z^t_j = sum_j lambda^{t+1}_j Z^t_j     (linkage)

This is the "discretionary" version with goal-program-like carry-overs.
"""

from __future__ import annotations
from typing import Optional, Sequence, List
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult


def dynamic_dea(panel_inputs, panel_outputs, panel_carryover, *,
                rts: str = "crs", orientation: str = "input",
                dmu_names: Optional[Sequence[str]] = None,
                solver: Optional[str] = None) -> DEAResult:
    """Tone–Tsutsui dynamic DEA (radial form, single carry-over)."""
    Xt = [np.asarray(p, float) for p in panel_inputs]
    Yt = [np.asarray(p, float) for p in panel_outputs]
    Zt = [np.asarray(p, float) for p in panel_carryover]
    T = len(Xt)
    n = Xt[0].shape[0]

    eff = np.zeros(n)

    for o in range(n):
        prob = pulp.LpProblem(f"DYN_{o}", pulp.LpMinimize if orientation == "input"
                              else pulp.LpMaximize)
        theta = pulp.LpVariable("theta")
        # one lambda vector per period
        L = [[pulp.LpVariable(f"l_{t}_{j}", lowBound=0) for j in range(n)] for t in range(T)]
        prob += theta

        for t in range(T):
            X = Xt[t]; Y = Yt[t]; Z = Zt[t]
            for i in range(X.shape[1]):
                if orientation == "input":
                    prob += pulp.lpSum(L[t][j] * X[j, i] for j in range(n)) <= theta * X[o, i]
                else:
                    prob += pulp.lpSum(L[t][j] * X[j, i] for j in range(n)) <= X[o, i]
            for r in range(Y.shape[1]):
                if orientation == "input":
                    prob += pulp.lpSum(L[t][j] * Y[j, r] for j in range(n)) >= Y[o, r]
                else:
                    prob += pulp.lpSum(L[t][j] * Y[j, r] for j in range(n)) >= theta * Y[o, r]
            if rts == "vrs":
                prob += pulp.lpSum(L[t]) == 1
            elif rts == "nirs":
                prob += pulp.lpSum(L[t]) <= 1
            elif rts == "ndrs":
                prob += pulp.lpSum(L[t]) >= 1

        # carry-over linkage between periods t and t+1
        for t in range(T - 1):
            Z = Zt[t]
            for k in range(Z.shape[1]):
                prob += pulp.lpSum(L[t][j] * Z[j, k] for j in range(n)) == \
                        pulp.lpSum(L[t + 1][j] * Z[j, k] for j in range(n))

        status = solve_lp(prob, solver=solver)
        eff[o] = pulp.value(theta) if pulp.LpStatus[status] == "Optimal" else np.nan

    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]
    return DEAResult(efficiency=eff, model="Dynamic-DEA",
                     orientation=orientation, dmu_names=names)


__all__ = ["dynamic_dea"]
