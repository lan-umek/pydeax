"""
Chance-constrained DEA — Cooper, Huang, Lelas, Li & Olesen (2002).

Suppose inputs / outputs are random with known means and standard
deviations.  We want to find weights so that the chance constraint

    Pr( sum_r u_r Y_{j,r} <= sum_i v_i X_{j,i} ) >= 1 - p

holds for every DMU j.  Under independent normality this reduces to the
deterministic equivalent

    sum_i v_i mu_X_{j,i} - sum_r u_r mu_Y_{j,r}
        - z_{1-p} * sqrt(  sum_i v_i^2 sd_X_{j,i}^2
                         + sum_r u_r^2 sd_Y_{j,r}^2 ) >= 0

which is a *second-order cone* program.  We solve it as an LP after a
diagonal upper bound (LP heuristic): replace the sqrt of the sum by an
upper bound  sum_i v_i sd_X_{j,i} + sum_r u_r sd_Y_{j,r}  (Bonferroni-type).
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp
from scipy.stats import norm

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import default_names, names_from


def chance_constrained(mean_inputs, mean_outputs, sd_inputs, sd_outputs, *,
                       p: float = 0.05, orientation: str = "input",
                       dmu_names: Optional[Sequence[str]] = None,
                       input_names: Optional[Sequence[str]] = None,
                       output_names: Optional[Sequence[str]] = None,
                       solver: Optional[str] = None) -> DEAResult:
    """Chance-constrained CCR (LP-Bonferroni approximation)."""
    muX = np.asarray(mean_inputs, float)
    muY = np.asarray(mean_outputs, float)
    sdX = np.asarray(sd_inputs, float)
    sdY = np.asarray(sd_outputs, float)
    n, m = muX.shape; s = muY.shape[1]
    z = norm.ppf(1 - p)

    eff = np.zeros(n)
    for o in range(n):
        prob = pulp.LpProblem(f"CCDEA_{o}", pulp.LpMaximize)
        v = [pulp.LpVariable(f"v_{i}", lowBound=0) for i in range(m)]
        u = [pulp.LpVariable(f"u_{r}", lowBound=0) for r in range(s)]
        # Numerator (output) - z * uncertainty
        prob += pulp.lpSum(u[r] * muY[o, r] for r in range(s)) \
                - z * pulp.lpSum(u[r] * sdY[o, r] for r in range(s))
        # Denominator (input + uncertainty) = 1
        prob += pulp.lpSum(v[i] * muX[o, i] for i in range(m)) \
              + z * pulp.lpSum(v[i] * sdX[o, i] for i in range(m)) == 1
        for j in range(n):
            prob += (pulp.lpSum(u[r] * muY[j, r] for r in range(s))
                     - z * pulp.lpSum(u[r] * sdY[j, r] for r in range(s))) - \
                    (pulp.lpSum(v[i] * muX[j, i] for i in range(m))
                     + z * pulp.lpSum(v[i] * sdX[j, i] for i in range(m))) <= 0
        status = solve_lp(prob, solver=solver)
        eff[o] = pulp.value(prob.objective) if pulp.LpStatus[status] == "Optimal" else np.nan

    names = list(dmu_names) if dmu_names else default_names(n)
    return DEAResult(
        efficiency=eff,
        model=f"Chance-constrained CCR (p={p})",
        orientation=orientation, dmu_names=names,
        input_names=names_from(muX, "x", input_names),
        output_names=names_from(muY, "y", output_names),
        extra={"p": p, "z": z},
    )


__all__ = ["chance_constrained"]
