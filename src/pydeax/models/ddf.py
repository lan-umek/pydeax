"""
Directional Distance Function (Chambers, Chung, Färe 1996).

Maximises   beta
subject to  X lambda <= x_o - beta * g_x
            Y lambda >= y_o + beta * g_y
            sum lambda = 1   (VRS)  or none (CRS)
            lambda >= 0,    beta free

with direction vector ``(g_x, g_y)``.  Default direction is ``(x_o, y_o)``
which gives the proportional DDF.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def ddf(inputs, outputs, *, rts: str = "crs",
        direction_input: Optional[np.ndarray] = None,
        direction_output: Optional[np.ndarray] = None,
        dmu_names: Optional[Sequence[str]] = None,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        solver: Optional[str] = None) -> DEAResult:
    """Directional distance function.

    direction_input / direction_output :
        Either (m,) / (s,) global direction vectors, or (n, m) / (n, s)
        per-DMU directions, or None to use the observed values (proportional).
    """
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    _, s = Y.shape

    Gx = _broadcast(direction_input, X, default=X)
    Gy = _broadcast(direction_output, Y, default=Y)

    beta = np.zeros(n)
    lam = np.zeros((n, n))

    for o in range(n):
        prob = pulp.LpProblem(f"DDF_{o}", pulp.LpMaximize)
        b = pulp.LpVariable("beta")  # free
        L = [pulp.LpVariable(f"lam_{j}", lowBound=0) for j in range(n)]

        prob += b
        for i in range(m):
            prob += pulp.lpSum(L[j] * X[j, i] for j in range(n)) <= X[o, i] - b * Gx[o, i]
        for r in range(s):
            prob += pulp.lpSum(L[j] * Y[j, r] for j in range(n)) >= Y[o, r] + b * Gy[o, r]

        if rts == "vrs":
            prob += pulp.lpSum(L) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(L) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(L) >= 1
        elif rts != "crs":
            raise ValueError(f"Unknown RTS: {rts}")

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            beta[o] = np.nan
            continue
        beta[o] = pulp.value(b)
        for j in range(n):
            lam[o, j] = max(pulp.value(L[j]) or 0.0, 0.0)

    # Convention: efficient => beta=0; we expose beta as "inefficiency"
    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=beta,            # NOTE: 0 = efficient
        lambdas=lam,
        targets_input=X - beta[:, None] * Gx,
        targets_output=Y + beta[:, None] * Gy,
        model="DDF", orientation="non-oriented",
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
        extra={"direction_input": Gx, "direction_output": Gy,
               "interpretation": "efficiency = beta (inefficiency); 0 = on frontier"},
    )


def _broadcast(g, ref, default):
    if g is None:
        return np.asarray(default, float)
    g = np.asarray(g, float)
    if g.ndim == 1:
        return np.broadcast_to(g, ref.shape).copy()
    if g.shape == ref.shape:
        return g
    raise ValueError(f"Direction has shape {g.shape}, expected {ref.shape} or 1-D")


__all__ = ["ddf"]
