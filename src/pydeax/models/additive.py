"""
Additive DEA model — Charnes, Cooper, Golany, Seiford & Stutz (1985).

    max  sum(s-) + sum(s+)
    s.t. sum_j lambda_j x_ij + s-_i = x_io        ∀ i
         sum_j lambda_j y_rj - s+_r = y_ro        ∀ r
         sum lambda = 1   (VRS; drop for CRS)
         lambda, s-, s+ >= 0

A DMU is efficient iff all slacks are zero.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def additive(inputs, outputs, *, rts: str = "vrs",
             weights_input: Optional[Sequence[float]] = None,
             weights_output: Optional[Sequence[float]] = None,
             dmu_names: Optional[Sequence[str]] = None,
             input_names: Optional[Sequence[str]] = None,
             output_names: Optional[Sequence[str]] = None,
             solver: Optional[str] = None) -> DEAResult:
    """Weighted additive DEA model."""
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    _, s = Y.shape

    w_in = np.ones(m) if weights_input is None else np.asarray(weights_input, float)
    w_out = np.ones(s) if weights_output is None else np.asarray(weights_output, float)

    eff = np.zeros(n)
    sl_in = np.zeros((n, m))
    sl_out = np.zeros((n, s))
    lam = np.zeros((n, n))

    for o in range(n):
        prob = pulp.LpProblem(f"ADD_{o}", pulp.LpMaximize)
        lambdas = [pulp.LpVariable(f"lam_{j}", lowBound=0) for j in range(n)]
        s_minus = [pulp.LpVariable(f"sm_{i}", lowBound=0) for i in range(m)]
        s_plus  = [pulp.LpVariable(f"sp_{r}", lowBound=0) for r in range(s)]

        prob += pulp.lpSum(w_in[i] * s_minus[i] for i in range(m)) + \
                pulp.lpSum(w_out[r] * s_plus[r] for r in range(s))

        for i in range(m):
            prob += pulp.lpSum(lambdas[j] * X[j, i] for j in range(n)) + s_minus[i] == X[o, i]
        for r in range(s):
            prob += pulp.lpSum(lambdas[j] * Y[j, r] for j in range(n)) - s_plus[r] == Y[o, r]

        if rts == "vrs":
            prob += pulp.lpSum(lambdas) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(lambdas) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(lambdas) >= 1
        elif rts != "crs":
            raise ValueError(f"Unknown RTS: {rts}")

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            eff[o] = np.nan
            continue

        # Additive "score" is the sum of slacks; efficiency boolean is score==0.
        sm = np.array([pulp.value(v) or 0.0 for v in s_minus])
        sp = np.array([pulp.value(v) or 0.0 for v in s_plus])
        sl_in[o] = sm
        sl_out[o] = sp
        for j in range(n):
            lam[o, j] = max(pulp.value(lambdas[j]) or 0.0, 0.0)
        eff[o] = float((w_in * sm).sum() + (w_out * sp).sum())

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=eff,
        slacks_input=sl_in, slacks_output=sl_out,
        lambdas=lam,
        targets_input=X - sl_in, targets_output=Y + sl_out,
        model="Additive", orientation="non-oriented",
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
        extra={"weights_input": w_in, "weights_output": w_out},
    )


__all__ = ["additive"]
