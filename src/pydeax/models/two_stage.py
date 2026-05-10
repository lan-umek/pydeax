"""
Two-stage DEA — Kao & Hwang (2008) relational model.

A common production system: in stage 1 inputs X produce intermediates Z,
which in stage 2 produce final outputs Y.

Kao–Hwang multiplier formulation (CRS):

    max  sum_r u_r y_ro
    s.t. sum_i v_i x_io = 1
         sum_p w_p z_po - sum_i v_i x_io <= 0     (stage-1 constraint per peer)
         sum_r u_r y_ro - sum_p w_p z_po <= 0     (stage-2 constraint per peer)
         u, v, w >= 0

Returns overall efficiency, plus stage-1 and stage-2 efficiencies which
are recovered from the optimal weights:

    e1 = sum_p w*_p z_po,
    e2 = sum_r u*_r y_ro / sum_p w*_p z_po
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def two_stage_relational(inputs, intermediates, outputs, *,
                         dmu_names: Optional[Sequence[str]] = None,
                         input_names: Optional[Sequence[str]] = None,
                         intermediate_names: Optional[Sequence[str]] = None,
                         output_names: Optional[Sequence[str]] = None,
                         solver: Optional[str] = None) -> DEAResult:
    """Two-stage DEA (Kao–Hwang relational, CRS, input-oriented)."""
    X, _ = validate_io(inputs, inputs)  # just for shape sanity
    X = np.asarray(inputs, float)
    Z = np.asarray(intermediates, float)
    Y = np.asarray(outputs, float)
    if Z.ndim == 1: Z = Z.reshape(-1, 1)
    if Y.ndim == 1: Y = Y.reshape(-1, 1)

    n, m = X.shape
    p = Z.shape[1]
    s = Y.shape[1]

    overall = np.zeros(n)
    e1 = np.zeros(n)
    e2 = np.zeros(n)

    for o in range(n):
        prob = pulp.LpProblem(f"TS_{o}", pulp.LpMaximize)
        v = [pulp.LpVariable(f"v_{i}", lowBound=0) for i in range(m)]
        w = [pulp.LpVariable(f"w_{k}", lowBound=0) for k in range(p)]
        u = [pulp.LpVariable(f"u_{r}", lowBound=0) for r in range(s)]

        prob += pulp.lpSum(u[r] * Y[o, r] for r in range(s))
        prob += pulp.lpSum(v[i] * X[o, i] for i in range(m)) == 1
        for j in range(n):
            prob += pulp.lpSum(w[k] * Z[j, k] for k in range(p)) - \
                    pulp.lpSum(v[i] * X[j, i] for i in range(m)) <= 0
        for j in range(n):
            prob += pulp.lpSum(u[r] * Y[j, r] for r in range(s)) - \
                    pulp.lpSum(w[k] * Z[j, k] for k in range(p)) <= 0

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            overall[o] = e1[o] = e2[o] = np.nan
            continue
        overall[o] = pulp.value(prob.objective)
        v_val = np.array([pulp.value(vi) or 0.0 for vi in v])
        w_val = np.array([pulp.value(wi) or 0.0 for wi in w])
        u_val = np.array([pulp.value(ui) or 0.0 for ui in u])
        z_o = float(w_val @ Z[o])
        x_o = float(v_val @ X[o])
        y_o = float(u_val @ Y[o])
        e1[o] = z_o / x_o if x_o > 0 else np.nan
        e2[o] = y_o / z_o if z_o > 0 else np.nan

    names = list(dmu_names) if dmu_names else default_names(n)
    return DEAResult(
        efficiency=overall,
        model="Two-stage Kao-Hwang",
        orientation="input",
        dmu_names=names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
        extra={"stage1_efficiency": e1, "stage2_efficiency": e2,
               "intermediate_names": list(intermediate_names) if intermediate_names
                                     else [f"z{i+1}" for i in range(p)]},
    )


__all__ = ["two_stage_relational"]
