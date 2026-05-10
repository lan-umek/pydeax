"""
Cross-efficiency (Sexton, Silkman & Hogan 1986; Doyle & Green 1994).

For each DMU we solve the multiplier-form CCR model and extract the
optimal weights.  Then DMU j's "cross-evaluation" of DMU k is the ratio
``sum_r u_{j,r} y_{k,r} / sum_i v_{j,i} x_{k,i}``.

Three secondary-objective variants are supported:

* ``"plain"``  — no secondary objective (any optimal weights).
* ``"benevolent"`` — maximise the average score given to other DMUs.
* ``"aggressive"`` — minimise it.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def cross_efficiency(inputs, outputs, *, secondary: str = "benevolent",
                     dmu_names: Optional[Sequence[str]] = None,
                     input_names: Optional[Sequence[str]] = None,
                     output_names: Optional[Sequence[str]] = None,
                     solver: Optional[str] = None) -> DEAResult:
    """Cross-efficiency matrix and average score per DMU."""
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    _, s = Y.shape

    # Step 1 — solve CCR for each DMU and store its self-efficiency
    self_eff = np.zeros(n)
    weights_v = np.zeros((n, m))
    weights_u = np.zeros((n, s))

    for o in range(n):
        # Standard multiplier form CCR (input-oriented):
        #   max u' y_o
        #   s.t. v' x_o = 1
        #        u' y_j - v' x_j <= 0 ∀ j
        #        u, v >= 0
        prob = pulp.LpProblem(f"CCR_mult_{o}", pulp.LpMaximize)
        v = [pulp.LpVariable(f"v_{i}", lowBound=0) for i in range(m)]
        u = [pulp.LpVariable(f"u_{r}", lowBound=0) for r in range(s)]
        prob += pulp.lpSum(u[r] * Y[o, r] for r in range(s))
        prob += pulp.lpSum(v[i] * X[o, i] for i in range(m)) == 1
        for j in range(n):
            prob += pulp.lpSum(u[r] * Y[j, r] for r in range(s)) - \
                    pulp.lpSum(v[i] * X[j, i] for i in range(m)) <= 0
        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            self_eff[o] = np.nan
            continue
        self_eff[o] = pulp.value(prob.objective)

        # Step 2 — secondary objective
        if secondary in ("benevolent", "aggressive"):
            sense = pulp.LpMaximize if secondary == "benevolent" else pulp.LpMinimize
            prob2 = pulp.LpProblem(f"CCR_2nd_{o}", sense)
            v2 = [pulp.LpVariable(f"v_{i}", lowBound=0) for i in range(m)]
            u2 = [pulp.LpVariable(f"u_{r}", lowBound=0) for r in range(s)]
            # Lock self-efficiency
            prob2 += pulp.lpSum(u2[r] * Y[o, r] for r in range(s)) == self_eff[o]
            prob2 += pulp.lpSum(v2[i] * X[o, i] for i in range(m)) == 1
            # Original peer constraints
            for j in range(n):
                prob2 += pulp.lpSum(u2[r] * Y[j, r] for r in range(s)) - \
                         pulp.lpSum(v2[i] * X[j, i] for i in range(m)) <= 0
            # Secondary obj — sum over peers k != o of  u'y_k / 1   (denom already normed)
            others = [k for k in range(n) if k != o]
            prob2 += pulp.lpSum(pulp.lpSum(u2[r] * Y[k, r] for r in range(s)) for k in others)
            status2 = solve_lp(prob2, solver=solver)
            if pulp.LpStatus[status2] == "Optimal":
                v_use = v2; u_use = u2
            else:
                v_use = v; u_use = u
        else:
            v_use = v; u_use = u

        weights_v[o] = [pulp.value(vi) or 0.0 for vi in v_use]
        weights_u[o] = [pulp.value(ui) or 0.0 for ui in u_use]

    # Step 3 — cross-evaluation matrix
    # E[d, k] = u_d . y_k / v_d . x_k  (row d evaluates DMU k)
    Ex = np.zeros((n, n))
    for d in range(n):
        for k in range(n):
            num = float(weights_u[d] @ Y[k])
            den = float(weights_v[d] @ X[k])
            Ex[d, k] = num / den if den > 0 else np.nan

    avg_cross = np.nanmean(Ex, axis=0)

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=avg_cross,
        model=f"CrossEff-{secondary}",
        orientation="input",
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
        extra={"cross_matrix": Ex, "self_efficiency": self_eff,
               "weights_v": weights_v, "weights_u": weights_u},
    )


__all__ = ["cross_efficiency"]
