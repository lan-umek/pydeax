"""
Super-efficiency (Andersen & Petersen 1993).

Same envelopment LP as the radial model, except DMU o is *excluded* from
the reference set.  The resulting score can exceed 1 for efficient DMUs
and is used to rank them.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def super_efficiency(inputs, outputs, *, rts: str = "crs",
                     orientation: str = "input",
                     dmu_names: Optional[Sequence[str]] = None,
                     input_names: Optional[Sequence[str]] = None,
                     output_names: Optional[Sequence[str]] = None,
                     solver: Optional[str] = None) -> DEAResult:
    """Andersen–Petersen super-efficiency."""
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    _, s = Y.shape
    eff = np.zeros(n)

    for o in range(n):
        idx = [j for j in range(n) if j != o]
        prob = pulp.LpProblem(f"SUP_{o}", pulp.LpMinimize if orientation == "input"
                              else pulp.LpMaximize)
        theta = pulp.LpVariable("theta")  # free
        L = [pulp.LpVariable(f"lam_{j}", lowBound=0) for j in idx]

        prob += theta

        if orientation == "input":
            for i in range(m):
                prob += pulp.lpSum(L[k] * X[idx[k], i] for k in range(n - 1)) <= theta * X[o, i]
            for r in range(s):
                prob += pulp.lpSum(L[k] * Y[idx[k], r] for k in range(n - 1)) >= Y[o, r]
        else:
            for i in range(m):
                prob += pulp.lpSum(L[k] * X[idx[k], i] for k in range(n - 1)) <= X[o, i]
            for r in range(s):
                prob += pulp.lpSum(L[k] * Y[idx[k], r] for k in range(n - 1)) >= theta * Y[o, r]

        if rts == "vrs":
            prob += pulp.lpSum(L) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(L) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(L) >= 1

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            # Infeasible → DMU is super-efficient with respect to this orientation;
            # convention: report +inf for input-oriented (or 0 for output-oriented).
            eff[o] = np.inf if orientation == "input" else 0.0
        else:
            eff[o] = pulp.value(theta)

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=eff,
        model=f"SuperEff-{rts.upper()}-{orientation}",
        orientation=orientation,
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )


__all__ = ["super_efficiency"]
