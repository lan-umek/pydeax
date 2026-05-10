"""Centralized Resource Allocation (CRA) - Lozano & Villa 2004.

Standard DEA evaluates each DMU in isolation. Centralized DEA assumes a
single central planner who can *reallocate* inputs and outputs across
DMUs to maximise aggregate output (or minimise aggregate input).

Mathematically: instead of asking "how efficient is DMU o?", we ask
"what is the best collective performance achievable if I, the planner,
am free to move resources between DMUs?".

Two orientations:

* :func:`centralized_input` - find the smallest aggregate input scaling
  factor :math:`\\theta_C \\in (0, 1]` such that the n DMUs can collectively
  produce *at least* the current aggregate output.

* :func:`centralized_output` - find the largest aggregate output scaling
  factor :math:`\\varphi_C \\geq 1` such that the n DMUs can collectively
  produce that level using *at most* the current aggregate input.

The reallocation is described by an n x n matrix of intensity weights
:math:`\\lambda_{jk}`, where row j gives the convex combination that
defines the j-th DMU's *new* operating point. The new input/output
matrices are :math:`X' = \\Lambda X` and :math:`Y' = \\Lambda Y`.

References
----------
Lozano, S. & Villa, G. (2004). Centralized resource allocation using
data envelopment analysis. *J. of Productivity Analysis* 22, 143-161.

Lozano, S. & Villa, G. (2005). Centralized DEA models with the
possibility of downsizing. *J. of the Operational Research Society*
56, 357-364.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any
import numpy as np
import pulp

from .._lp import solve_lp
from .._utils import _as_2d, default_names


def _add_rts_per_unit(prob, Lam_rows, rts: str, n: int):
    """For each new DMU j, apply the RTS constraint to its lambda row."""
    if rts == "vrs":
        for j in range(n):
            prob += pulp.lpSum(Lam_rows[j]) == 1
    elif rts == "nirs":
        for j in range(n):
            prob += pulp.lpSum(Lam_rows[j]) <= 1
    elif rts == "ndrs":
        for j in range(n):
            prob += pulp.lpSum(Lam_rows[j]) >= 1
    elif rts != "crs":
        raise ValueError(f"Unknown RTS '{rts}'.")


# ---------------------------------------------------------------------------
# Input-oriented CRA
# ---------------------------------------------------------------------------
def centralized_input(inputs, outputs, *,
                        rts: str = "vrs",
                        dmu_names: Optional[Sequence[str]] = None,
                        solver: Optional[str] = None) -> Dict[str, Any]:
    """Lozano-Villa centralized input-oriented model.

    Solves

        min  theta_C
        s.t. sum_j sum_k lambda_{jk} * x_ki <= theta_C * sum_o x_oi   for all i
             sum_j sum_k lambda_{jk} * y_kr >= sum_o y_or              for all r
             sum_k lambda_{jk} = 1   (VRS, per j)
             lambda_{jk} >= 0

    Returns
    -------
    dict
        ``theta_central``        - aggregate input contraction factor
        ``lambdas``              - n x n intensity matrix (row j -> j's new mix)
        ``new_inputs``           - X' = Lambda X (n x m)
        ``new_outputs``          - Y' = Lambda Y (n x s)
        ``input_change``         - X' - X, per-DMU per-input change
        ``output_change``        - Y' - Y, per-DMU per-output change
        ``agg_input_before/after``  - per-input aggregate input
        ``agg_output_before/after`` - per-output aggregate output
        ``input_savings_pct``    - 100 * (1 - theta_central) summary
        ``feasible``, ``status``
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    if Y.shape[0] != n:
        raise ValueError("inputs and outputs must have the same n rows.")

    agg_x = X.sum(axis=0)   # length m
    agg_y = Y.sum(axis=0)   # length s

    prob = pulp.LpProblem("CRA_input", pulp.LpMinimize)
    theta = pulp.LpVariable("theta", lowBound=0)
    Lam = [[pulp.LpVariable(f"L_{j}_{k}", lowBound=0) for k in range(n)]
           for j in range(n)]

    prob += theta

    for i in range(m):
        prob += (pulp.lpSum(Lam[j][k] * X[k, i]
                             for j in range(n) for k in range(n))
                 <= theta * agg_x[i])
    for r in range(s):
        prob += (pulp.lpSum(Lam[j][k] * Y[k, r]
                             for j in range(n) for k in range(n))
                 >= agg_y[r])

    _add_rts_per_unit(prob, Lam, rts, n)

    status = solve_lp(prob, solver=solver)
    status_str = pulp.LpStatus[status]
    if status_str != "Optimal":
        return {"feasible": False, "status": status_str}

    theta_val = float(pulp.value(theta) or 0.0)
    lam = np.array([[float(pulp.value(Lam[j][k]) or 0.0) for k in range(n)]
                    for j in range(n)])
    new_X = lam @ X
    new_Y = lam @ Y
    return {
        "feasible":           True,
        "status":             status_str,
        "theta_central":      theta_val,
        "input_savings_pct":  100.0 * (1.0 - theta_val),
        "lambdas":            lam,
        "new_inputs":         new_X,
        "new_outputs":        new_Y,
        "input_change":       new_X - X,
        "output_change":      new_Y - Y,
        "agg_input_before":   agg_x,
        "agg_input_after":    new_X.sum(axis=0),
        "agg_output_before":  agg_y,
        "agg_output_after":   new_Y.sum(axis=0),
        "rts":                rts,
        "dmu_names":          (list(dmu_names) if dmu_names is not None
                               else default_names(n)),
    }


# ---------------------------------------------------------------------------
# Output-oriented CRA
# ---------------------------------------------------------------------------
def centralized_output(inputs, outputs, *,
                         rts: str = "vrs",
                         dmu_names: Optional[Sequence[str]] = None,
                         solver: Optional[str] = None) -> Dict[str, Any]:
    """Lozano-Villa centralized output-oriented model.

    Solves

        max  phi_C
        s.t. sum_j sum_k lambda_{jk} * x_ki <= sum_o x_oi             for all i
             sum_j sum_k lambda_{jk} * y_kr >= phi_C * sum_o y_or     for all r
             sum_k lambda_{jk} = 1  (VRS, per j)
             lambda_{jk} >= 0

    Returns the same dict shape as :func:`centralized_input`, with
    ``phi_central`` (>= 1) and ``output_growth_pct`` instead of theta.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    if Y.shape[0] != n:
        raise ValueError("inputs and outputs must have the same n rows.")

    agg_x = X.sum(axis=0)
    agg_y = Y.sum(axis=0)

    prob = pulp.LpProblem("CRA_output", pulp.LpMaximize)
    phi = pulp.LpVariable("phi", lowBound=0)
    Lam = [[pulp.LpVariable(f"L_{j}_{k}", lowBound=0) for k in range(n)]
           for j in range(n)]

    prob += phi

    for i in range(m):
        prob += (pulp.lpSum(Lam[j][k] * X[k, i]
                             for j in range(n) for k in range(n))
                 <= agg_x[i])
    for r in range(s):
        prob += (pulp.lpSum(Lam[j][k] * Y[k, r]
                             for j in range(n) for k in range(n))
                 >= phi * agg_y[r])

    _add_rts_per_unit(prob, Lam, rts, n)

    status = solve_lp(prob, solver=solver)
    status_str = pulp.LpStatus[status]
    if status_str != "Optimal":
        return {"feasible": False, "status": status_str}

    phi_val = float(pulp.value(phi) or 0.0)
    lam = np.array([[float(pulp.value(Lam[j][k]) or 0.0) for k in range(n)]
                    for j in range(n)])
    new_X = lam @ X
    new_Y = lam @ Y
    return {
        "feasible":            True,
        "status":              status_str,
        "phi_central":         phi_val,
        "output_growth_pct":   100.0 * (phi_val - 1.0),
        "lambdas":             lam,
        "new_inputs":          new_X,
        "new_outputs":         new_Y,
        "input_change":        new_X - X,
        "output_change":       new_Y - Y,
        "agg_input_before":    agg_x,
        "agg_input_after":     new_X.sum(axis=0),
        "agg_output_before":   agg_y,
        "agg_output_after":    new_Y.sum(axis=0),
        "rts":                 rts,
        "dmu_names":           (list(dmu_names) if dmu_names is not None
                                else default_names(n)),
    }


__all__ = ["centralized_input", "centralized_output"]
