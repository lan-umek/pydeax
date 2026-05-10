"""
Russell measures.

* :func:`russell` — Russell input measure (Färe & Lovell 1978).  Allows
  variable contractions per input dimension.
* :func:`erm` — Enhanced Russell Measure / Pastor–Ruiz–Sirvent ERM, which
  is equivalent to Tone's SBM but expressed in another form.

The Russell input measure for DMU o is

    min   (1/m) sum_i theta_i
    s.t.  X lambda <= diag(theta) x_o
          Y lambda >= y_o
          lambda >= 0,  theta_i in (0, 1]

It is non-linear because we have m thetas in the objective; for the
input-orientation case it is still solvable as an LP because only
upper-bounds appear.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def russell(inputs, outputs, *, rts: str = "crs",
            dmu_names: Optional[Sequence[str]] = None,
            input_names: Optional[Sequence[str]] = None,
            output_names: Optional[Sequence[str]] = None,
            solver: Optional[str] = None) -> DEAResult:
    """Russell input measure of efficiency."""
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    _, s = Y.shape

    eff = np.zeros(n)
    lam = np.zeros((n, n))

    for o in range(n):
        prob = pulp.LpProblem(f"Russell_{o}", pulp.LpMinimize)
        theta = [pulp.LpVariable(f"th_{i}", lowBound=0, upBound=1) for i in range(m)]
        L = [pulp.LpVariable(f"lam_{j}", lowBound=0) for j in range(n)]

        prob += pulp.lpSum(theta) / m

        for i in range(m):
            prob += pulp.lpSum(L[j] * X[j, i] for j in range(n)) <= theta[i] * X[o, i]
        for r in range(s):
            prob += pulp.lpSum(L[j] * Y[j, r] for j in range(n)) >= Y[o, r]

        if rts == "vrs":
            prob += pulp.lpSum(L) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(L) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(L) >= 1

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            eff[o] = np.nan
            continue
        eff[o] = float(pulp.value(prob.objective))
        for j in range(n):
            lam[o, j] = max(pulp.value(L[j]) or 0.0, 0.0)

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=eff, lambdas=lam,
        model="Russell-input", orientation="input",
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )


def erm(inputs, outputs, **kwargs) -> DEAResult:
    """Enhanced Russell Measure — equivalent to non-oriented SBM."""
    from .sbm import sbm
    res = sbm(inputs, outputs, orientation="non-oriented", **kwargs)
    res.model = "ERM (=SBM-non-oriented)"
    return res


__all__ = ["russell", "erm"]
