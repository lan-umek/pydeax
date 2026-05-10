"""
Slacks-Based Measure (SBM) — Tone (2001).

The SBM score is

    rho* = min  (1 - (1/m) sum_i s-_i / x_io) /
                (1 + (1/s) sum_r s+_r / y_ro)
    s.t. x_o = X lambda + s-      (s- >= 0)
         y_o = Y lambda - s+      (s+ >= 0)
         lambda >= 0  (CRS)  or  sum lambda = 1  (VRS)

We linearise via the Charnes–Cooper transformation:

    let t > 0,  Lambda = t lambda,  S- = t s-,  S+ = t s+,
    and rescale so that the denominator equals 1.  The objective then
    becomes

        min  t - (1/m) sum_i S-_i / x_io
        s.t. t + (1/s) sum_r S+_r / y_ro = 1
             t x_o = X Lambda + S-
             t y_o = Y Lambda - S+
             Lambda, S-, S+ >= 0,  t > 0
             (VRS:  sum Lambda = t)

The recovered SBM score is exactly the optimal objective value.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def sbm(inputs, outputs, *, rts: str = "crs", orientation: str = "non-oriented",
        dmu_names: Optional[Sequence[str]] = None,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        solver: Optional[str] = None) -> DEAResult:
    """SBM efficiency (CRS / VRS / NIRS / NDRS).

    Parameters
    ----------
    orientation : {'non-oriented', 'input', 'output'}
        Non-oriented is Tone's classic SBM; input and output are the
        oriented variants where one of the slack terms is dropped.
    """
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    _, s = Y.shape

    eff = np.zeros(n)
    sl_in = np.zeros((n, m))
    sl_out = np.zeros((n, s))
    lam = np.zeros((n, n))

    for o in range(n):
        x_o = X[o]
        y_o = Y[o]
        if (x_o <= 0).any() or (y_o <= 0).any():
            # SBM requires positive data; mark and continue
            eff[o] = np.nan
            continue

        prob = pulp.LpProblem(f"SBM_{o}", pulp.LpMinimize)
        t = pulp.LpVariable("t", lowBound=1e-9)
        Lambda = [pulp.LpVariable(f"Lam_{j}", lowBound=0) for j in range(n)]
        S_minus = [pulp.LpVariable(f"Sm_{i}", lowBound=0) for i in range(m)]
        S_plus  = [pulp.LpVariable(f"Sp_{r}", lowBound=0) for r in range(s)]

        if orientation == "non-oriented":
            prob += t - (1.0 / m) * pulp.lpSum(S_minus[i] / x_o[i] for i in range(m))
            prob += t + (1.0 / s) * pulp.lpSum(S_plus[r] / y_o[r] for r in range(s)) == 1
        elif orientation == "input":
            prob += t - (1.0 / m) * pulp.lpSum(S_minus[i] / x_o[i] for i in range(m))
            prob += t == 1   # denominator fixed to 1 (input-oriented)
        elif orientation == "output":
            prob += t  # objective is t, denominator => 1
            prob += t + (1.0 / s) * pulp.lpSum(S_plus[r] / y_o[r] for r in range(s)) == 1
        else:
            raise ValueError("orientation must be 'non-oriented', 'input' or 'output'")

        for i in range(m):
            prob += pulp.lpSum(Lambda[j] * X[j, i] for j in range(n)) + S_minus[i] == t * x_o[i]
        for r in range(s):
            prob += pulp.lpSum(Lambda[j] * Y[j, r] for j in range(n)) - S_plus[r] == t * y_o[r]

        if rts == "vrs":
            prob += pulp.lpSum(Lambda) == t
        elif rts == "nirs":
            prob += pulp.lpSum(Lambda) <= t
        elif rts == "ndrs":
            prob += pulp.lpSum(Lambda) >= t
        elif rts != "crs":
            raise ValueError(f"Unknown RTS: {rts}")

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            eff[o] = np.nan
            continue

        t_val = pulp.value(t) or 1e-9
        eff[o] = float(pulp.value(prob.objective))
        for j in range(n):
            lam[o, j] = (pulp.value(Lambda[j]) or 0.0) / t_val
        for i in range(m):
            sl_in[o, i] = (pulp.value(S_minus[i]) or 0.0) / t_val
        for r in range(s):
            sl_out[o, r] = (pulp.value(S_plus[r]) or 0.0) / t_val

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=eff,
        slacks_input=sl_in, slacks_output=sl_out,
        lambdas=lam,
        targets_input=X - sl_in, targets_output=Y + sl_out,
        model=f"SBM-{orientation}", orientation=orientation,
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )


__all__ = ["sbm"]
