"""
Counterfactual targets: minimum L1 change to put a DMU on the frontier.

Standard radial DEA tells DMU o "scale your inputs by theta".  But that
projection is often not minimal-distance: many DMUs would prefer the
SMALLEST POSSIBLE change.  We solve

    min      sum_i (delta_x^-_i / x_io) + sum_r (delta_y^+_r / y_or)
    s.t.     sum_j lambda_j x_ij <= x_io - delta_x^-_i      (delta_x^- >= 0)
             sum_j lambda_j y_rj >= y_ro + delta_y^+_r       (delta_y^+ >= 0)
             VRS:  sum lambda = 1
             lambda >= 0

This is a *normalised* additive model.  The result is an "actionable"
plan: reduce input i by delta_x^-_i and increase output r by delta_y^+_r.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd
import pulp

from .._lp import solve_lp
from .._utils import validate_io


def counterfactual_target(inputs, outputs, *, dmu: int = 0,
                           rts: str = "vrs",
                           input_only: bool = False,
                           output_only: bool = False,
                           input_names: Optional[Sequence[str]] = None,
                           output_names: Optional[Sequence[str]] = None,
                           solver: Optional[str] = None) -> pd.DataFrame:
    """Smallest L1-normalised change in inputs/outputs that lifts the DMU
    to the frontier.

    Parameters
    ----------
    input_only / output_only :
        If True, allow changes in only one orientation.
    """
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    s = Y.shape[1]
    in_names = list(input_names) if input_names is not None else \
               [f"x{i+1}" for i in range(m)]
    out_names = list(output_names) if output_names is not None else \
                [f"y{r+1}" for r in range(s)]

    prob = pulp.LpProblem("counterfactual", pulp.LpMinimize)
    L = [pulp.LpVariable(f"l_{j}", lowBound=0) for j in range(n)]
    dxm = [pulp.LpVariable(f"dx_{i}", lowBound=0) for i in range(m)]
    dyp = [pulp.LpVariable(f"dy_{r}", lowBound=0) for r in range(s)]

    obj = 0
    if not output_only:
        obj += pulp.lpSum(dxm[i] / X[dmu, i] if X[dmu, i] > 0 else dxm[i] for i in range(m))
    if not input_only:
        obj += pulp.lpSum(dyp[r] / Y[dmu, r] if Y[dmu, r] > 0 else dyp[r] for r in range(s))
    prob += obj

    for i in range(m):
        if output_only:
            prob += pulp.lpSum(L[j] * X[j, i] for j in range(n)) <= X[dmu, i]
        else:
            prob += pulp.lpSum(L[j] * X[j, i] for j in range(n)) <= X[dmu, i] - dxm[i]
    for r in range(s):
        if input_only:
            prob += pulp.lpSum(L[j] * Y[j, r] for j in range(n)) >= Y[dmu, r]
        else:
            prob += pulp.lpSum(L[j] * Y[j, r] for j in range(n)) >= Y[dmu, r] + dyp[r]
    if rts == "vrs":
        prob += pulp.lpSum(L) == 1
    elif rts == "nirs":
        prob += pulp.lpSum(L) <= 1
    elif rts == "ndrs":
        prob += pulp.lpSum(L) >= 1

    status = solve_lp(prob, solver=solver)
    if pulp.LpStatus[status] != "Optimal":
        return pd.DataFrame()

    rows = []
    for i in range(m):
        d = pulp.value(dxm[i]) or 0.0
        if d > 1e-9 or not output_only:
            rows.append({
                "feature": in_names[i],
                "role": "input",
                "current": float(X[dmu, i]),
                "target": float(X[dmu, i] - d),
                "change_abs": -float(d),
                "change_pct": -100.0 * d / X[dmu, i] if X[dmu, i] > 0 else 0.0,
            })
    for r in range(s):
        d = pulp.value(dyp[r]) or 0.0
        if d > 1e-9 or not input_only:
            rows.append({
                "feature": out_names[r],
                "role": "output",
                "current": float(Y[dmu, r]),
                "target": float(Y[dmu, r] + d),
                "change_abs": float(d),
                "change_pct": 100.0 * d / Y[dmu, r] if Y[dmu, r] > 0 else 0.0,
            })
    df = pd.DataFrame(rows).set_index("feature")
    df.attrs["objective"] = float(pulp.value(prob.objective))
    df.attrs["dmu"] = int(dmu)
    return df


__all__ = ["counterfactual_target"]
