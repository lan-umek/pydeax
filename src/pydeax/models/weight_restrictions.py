"""
Multiplier-form CCR with **assurance regions** (Type I) — Thompson et al. (1986).

We solve the multiplier form CCR LP and add bounds of the form

    L_ij <= u_i / u_j <= U_ij

(rewritten as linear inequalities ``u_i - L_ij u_j >= 0`` etc.).
Same for input weights ``v``.

Pass restrictions as a list of dicts:
    [{"type": "u_ratio", "i": 0, "j": 1, "low": 0.5, "up": 2.0},
     {"type": "v_ratio", "i": 0, "j": 1, "low": 1.0, "up": 3.0},
     {"type": "u_lb", "i": 2, "value": 0.01},
     ...]
"""

from __future__ import annotations
from typing import Optional, Sequence, List, Dict, Any
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


def ccr_with_weight_restrictions(inputs, outputs, *, restrictions: List[Dict[str, Any]],
                                 orientation: str = "input",
                                 dmu_names: Optional[Sequence[str]] = None,
                                 input_names: Optional[Sequence[str]] = None,
                                 output_names: Optional[Sequence[str]] = None,
                                 solver: Optional[str] = None) -> DEAResult:
    """Multiplier-form CCR with linear weight restrictions."""
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    _, s = Y.shape
    eff = np.zeros(n)

    for o in range(n):
        prob = pulp.LpProblem(f"CCR_AR_{o}",
                              pulp.LpMaximize if orientation == "input" else pulp.LpMinimize)
        v = [pulp.LpVariable(f"v_{i}", lowBound=0) for i in range(m)]
        u = [pulp.LpVariable(f"u_{r}", lowBound=0) for r in range(s)]

        if orientation == "input":
            prob += pulp.lpSum(u[r] * Y[o, r] for r in range(s))
            prob += pulp.lpSum(v[i] * X[o, i] for i in range(m)) == 1
        else:
            prob += pulp.lpSum(v[i] * X[o, i] for i in range(m))
            prob += pulp.lpSum(u[r] * Y[o, r] for r in range(s)) == 1

        for j in range(n):
            prob += pulp.lpSum(u[r] * Y[j, r] for r in range(s)) - \
                    pulp.lpSum(v[i] * X[j, i] for i in range(m)) <= 0

        for r in restrictions:
            t = r["type"]
            if t == "u_ratio":
                if "low" in r:  prob += u[r["i"]] - r["low"] * u[r["j"]] >= 0
                if "up"  in r:  prob += u[r["i"]] - r["up"]  * u[r["j"]] <= 0
            elif t == "v_ratio":
                if "low" in r:  prob += v[r["i"]] - r["low"] * v[r["j"]] >= 0
                if "up"  in r:  prob += v[r["i"]] - r["up"]  * v[r["j"]] <= 0
            elif t == "u_lb":
                prob += u[r["i"]] >= r["value"]
            elif t == "u_ub":
                prob += u[r["i"]] <= r["value"]
            elif t == "v_lb":
                prob += v[r["i"]] >= r["value"]
            elif t == "v_ub":
                prob += v[r["i"]] <= r["value"]
            else:
                raise ValueError(f"Unknown restriction type: {t}")

        status = solve_lp(prob, solver=solver)
        eff[o] = pulp.value(prob.objective) if pulp.LpStatus[status] == "Optimal" else np.nan

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=eff,
        model="CCR + assurance regions",
        orientation=orientation,
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
        extra={"restrictions": restrictions},
    )


__all__ = ["ccr_with_weight_restrictions"]
