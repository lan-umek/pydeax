"""Benefit-of-the-Doubt composite indicators."""
from __future__ import annotations
from typing import Optional, Sequence, List, Dict, Any
import numpy as np
import pandas as pd
import pulp

from .._lp import solve_lp


def bod_composite(indicators, *, dmu_names: Optional[Sequence[str]] = None,
                  indicator_names: Optional[Sequence[str]] = None,
                  solver: Optional[str] = None) -> pd.DataFrame:
    """Standard Benefit-of-the-Doubt composite score per DMU.

    For DMU o:
        max  sum_r u_r y_ro
        s.t. sum_r u_r y_rj <= 1   for all j
             u >= 0

    Returns DataFrame with columns ``[score, optimal_weights_for_each_indicator]``.
    """
    Y = np.asarray(indicators, float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    n, s = Y.shape
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]
    ind_names = list(indicator_names) if indicator_names else [f"y{r+1}" for r in range(s)]

    score = np.zeros(n)
    weights = np.zeros((n, s))
    for o in range(n):
        prob = pulp.LpProblem(f"bod_{o}", pulp.LpMaximize)
        u = [pulp.LpVariable(f"u_{r}", lowBound=0) for r in range(s)]
        prob += pulp.lpSum(u[r] * Y[o, r] for r in range(s))
        for j in range(n):
            prob += pulp.lpSum(u[r] * Y[j, r] for r in range(s)) <= 1
        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            score[o] = np.nan; continue
        score[o] = float(pulp.value(prob.objective))
        weights[o] = [float(pulp.value(ui) or 0.0) for ui in u]

    df = pd.DataFrame({"BoD_score": score}, index=names)
    for r, name in enumerate(ind_names):
        df[f"weight_{name}"] = weights[:, r]
    return df


def bod_composite_with_restrictions(indicators, *,
                                     bounds: Optional[List[Dict[str, Any]]] = None,
                                     pie_shares: Optional[Dict[str, float]] = None,
                                     dmu_names: Optional[Sequence[str]] = None,
                                     indicator_names: Optional[Sequence[str]] = None,
                                     solver: Optional[str] = None) -> pd.DataFrame:
    """BoD with weight restrictions, e.g. lower/upper bounds on each
    indicator's weight share.

    bounds : list of {"i": <indicator_index>, "low": <%>, "up": <%>}
        each value is a fraction of total weight, e.g. {"i": 0, "low": 0.10}
        means indicator 0 must contribute at least 10 percent of the score.
    """
    Y = np.asarray(indicators, float)
    if Y.ndim == 1: Y = Y.reshape(-1, 1)
    n, s = Y.shape
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]
    ind_names = list(indicator_names) if indicator_names else [f"y{r+1}" for r in range(s)]

    score = np.zeros(n)
    weights = np.zeros((n, s))

    for o in range(n):
        prob = pulp.LpProblem(f"bod_r_{o}", pulp.LpMaximize)
        u = [pulp.LpVariable(f"u_{r}", lowBound=0) for r in range(s)]
        prob += pulp.lpSum(u[r] * Y[o, r] for r in range(s))
        for j in range(n):
            prob += pulp.lpSum(u[r] * Y[j, r] for r in range(s)) <= 1
        # Pie-share restrictions (weight * own_value / total >= low etc.)
        for b in (bounds or []):
            i = b["i"]; obj = pulp.lpSum(u[r] * Y[o, r] for r in range(s))
            if "low" in b:
                prob += u[i] * Y[o, i] - b["low"] * obj >= 0
            if "up" in b:
                prob += u[i] * Y[o, i] - b["up"]  * obj <= 0
        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            score[o] = np.nan; continue
        score[o] = float(pulp.value(prob.objective))
        weights[o] = [float(pulp.value(ui) or 0.0) for ui in u]

    df = pd.DataFrame({"BoD_score": score}, index=names)
    for r, name in enumerate(ind_names):
        df[f"weight_{name}"] = weights[:, r]
    return df


__all__ = ["bod_composite", "bod_composite_with_restrictions"]
