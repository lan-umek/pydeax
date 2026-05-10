"""Inverse DEA - resource planning under preserved efficiency.

The forward DEA problem asks "given (X, Y), what is the efficiency of DMU o?".
Inverse DEA flips this: "given a target *change* in outputs (or inputs),
what change in the other side preserves the DMU's efficiency level?".

Two main building blocks:

* :func:`inverse_input_change` - given an output change Delta_y, find the
  *minimum* input change Delta_x such that the new DMU
  ``(x_o + Delta_x, y_o + Delta_y)`` still has efficiency >= theta_target.
  Capacity-planning use: "if we want to grow outputs by 10 %, how many
  more doctors / nurses / beds do we need?".

* :func:`inverse_output_change` - given an input change Delta_x, find the
  *maximum* output change Delta_y under the same constraint.
  Cost / resource-cut use: "if we add 5 more doctors, how much more
  patient throughput is sustainable at our current efficiency?".

Both LPs follow the Wei, Zhang & Zhang (2000) formulation, generalised by
Hadi-Vencheh & Saati (2008) and Jahanshahloo et al.

References
----------
Wei, Q., Zhang, J. & Zhang, X. (2000). An inverse DEA model for inputs/
outputs estimate. *European Journal of Operational Research* 121, 151-163.

Hadi-Vencheh, A., Foroughi, A.A. & Soleimani-damaneh, M. (2008). A DEA
model for resource allocation. *Economic Modelling* 25, 983-993.

Jahanshahloo, G.R. et al. (2004). Sensitivity and stability of the
classifications of returns to scale in DEA. *European Journal of
Operational Research* 156(1), 168-177.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any
import numpy as np
import pulp

from .._lp import solve_lp
from .._utils import _as_2d


def _resolve_target_efficiency(X, Y, dmu_index, target_efficiency,
                                 rts, orientation):
    """Compute the current input-oriented efficiency if no target supplied."""
    if target_efficiency is not None:
        return float(target_efficiency)
    from .radial import bcc, ccr, nirs, ndrs
    fn = {"crs": ccr, "vrs": bcc, "nirs": nirs, "ndrs": ndrs}.get(rts)
    if fn is None:
        raise ValueError(f"Unknown RTS '{rts}' for default-efficiency lookup.")
    res = fn(X, Y, orientation=orientation)
    return float(res.efficiency[dmu_index])


def _add_rts_constraint(prob, Lam, rts: str):
    if rts == "vrs":
        prob += pulp.lpSum(Lam) == 1
    elif rts == "nirs":
        prob += pulp.lpSum(Lam) <= 1
    elif rts == "ndrs":
        prob += pulp.lpSum(Lam) >= 1
    elif rts != "crs":
        raise ValueError(f"Unknown RTS '{rts}'.")


# ---------------------------------------------------------------------------
# Inverse: given Delta_y, find min Delta_x
# ---------------------------------------------------------------------------
def inverse_input_change(inputs, outputs, dmu_index: int,
                           delta_outputs,
                           *,
                           target_efficiency: Optional[float] = None,
                           rts: str = "vrs",
                           weights: Optional[Sequence[float]] = None,
                           solver: Optional[str] = None) -> Dict[str, Any]:
    """Find the minimum input increase that supports a given output increase.

    Solves

        min  sum_i  w_i * Delta_x_i
        s.t. sum_j lambda_j * x_ji <= theta * (x_oi + Delta_x_i)   for all i
             sum_j lambda_j * y_jr >= y_or + Delta_y_r              for all r
             sum_j lambda_j = 1   (VRS, by default)
             Delta_x_i >= 0,  lambda_j >= 0

    where ``theta`` is the input-oriented efficiency of DMU o (or
    ``target_efficiency`` if supplied).

    Parameters
    ----------
    inputs, outputs : array-like
        n x m and n x s matrices.
    dmu_index : int
        Index of the DMU to plan around.
    delta_outputs : array-like
        Required output change vector, length s. Use 0 for outputs you
        don't want to constrain to grow.
    target_efficiency : float, optional
        If None, uses the DMU's current input-oriented efficiency.
    rts : {'crs', 'vrs', 'nirs', 'ndrs'}
    weights : sequence of float, optional
        Per-input weights in the objective (default uniform).
    solver : str, optional

    Returns
    -------
    dict with keys
        ``status``           - LP status string
        ``feasible``         - bool
        ``target_efficiency``- the theta used
        ``delta_inputs``     - solution Delta_x (length m)
        ``delta_outputs``    - the supplied Delta_y (echo)
        ``new_inputs``       - x_o + Delta_x
        ``new_outputs``      - y_o + Delta_y
        ``lambdas``          - lambda vector (length n)
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    if not (0 <= dmu_index < n):
        raise IndexError(f"dmu_index {dmu_index} out of range [0, {n}).")
    o = dmu_index
    x_o = X[o]; y_o = Y[o]
    dy = np.asarray(delta_outputs, float).reshape(-1)
    if dy.shape[0] != s:
        raise ValueError(f"delta_outputs must have length s={s}.")

    w = (np.ones(m) if weights is None
         else np.asarray(weights, float).reshape(-1))
    if w.shape[0] != m:
        raise ValueError(f"weights must have length m={m}.")

    theta = _resolve_target_efficiency(X, Y, o, target_efficiency,
                                          rts, orientation="input")

    prob = pulp.LpProblem(f"inv_in_{o}", pulp.LpMinimize)
    Lam = [pulp.LpVariable(f"L_{j}", lowBound=0) for j in range(n)]
    Dx  = [pulp.LpVariable(f"Dx_{i}", lowBound=0) for i in range(m)]

    prob += pulp.lpSum(w[i] * Dx[i] for i in range(m))

    for i in range(m):
        prob += (pulp.lpSum(Lam[j] * X[j, i] for j in range(n))
                 <= theta * (x_o[i] + Dx[i]))
    for r in range(s):
        prob += (pulp.lpSum(Lam[j] * Y[j, r] for j in range(n))
                 >= y_o[r] + dy[r])

    _add_rts_constraint(prob, Lam, rts)

    status = solve_lp(prob, solver=solver)
    status_str = pulp.LpStatus[status]
    if status_str != "Optimal":
        return {"status": status_str, "feasible": False,
                "target_efficiency": theta,
                "delta_outputs": dy}

    delta_x = np.array([float(pulp.value(Dx[i]) or 0.0) for i in range(m)])
    lam = np.array([float(pulp.value(Lam[j]) or 0.0) for j in range(n)])
    return {
        "status":            status_str,
        "feasible":          True,
        "target_efficiency": theta,
        "delta_inputs":      delta_x,
        "delta_outputs":     dy,
        "new_inputs":        x_o + delta_x,
        "new_outputs":       y_o + dy,
        "lambdas":           lam,
    }


# ---------------------------------------------------------------------------
# Inverse: given Delta_x, find max Delta_y
# ---------------------------------------------------------------------------
def inverse_output_change(inputs, outputs, dmu_index: int,
                            delta_inputs,
                            *,
                            target_efficiency: Optional[float] = None,
                            rts: str = "vrs",
                            weights: Optional[Sequence[float]] = None,
                            solver: Optional[str] = None) -> Dict[str, Any]:
    """Find the maximum output increase achievable from a given input increase.

    Solves

        max  sum_r  w_r * Delta_y_r
        s.t. sum_j lambda_j * x_ji <= theta * (x_oi + Delta_x_i)   for all i
             sum_j lambda_j * y_jr >= y_or + Delta_y_r              for all r
             sum_j lambda_j = 1   (VRS, by default)
             Delta_y_r >= 0,  lambda_j >= 0

    Returns the same dict shape as :func:`inverse_input_change`, with
    ``delta_outputs`` being the solution and ``delta_inputs`` the supplied
    input change.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    if not (0 <= dmu_index < n):
        raise IndexError(f"dmu_index {dmu_index} out of range [0, {n}).")
    o = dmu_index
    x_o = X[o]; y_o = Y[o]
    dx = np.asarray(delta_inputs, float).reshape(-1)
    if dx.shape[0] != m:
        raise ValueError(f"delta_inputs must have length m={m}.")

    w = (np.ones(s) if weights is None
         else np.asarray(weights, float).reshape(-1))
    if w.shape[0] != s:
        raise ValueError(f"weights must have length s={s}.")

    theta = _resolve_target_efficiency(X, Y, o, target_efficiency,
                                          rts, orientation="input")

    prob = pulp.LpProblem(f"inv_out_{o}", pulp.LpMaximize)
    Lam = [pulp.LpVariable(f"L_{j}", lowBound=0) for j in range(n)]
    Dy  = [pulp.LpVariable(f"Dy_{r}", lowBound=0) for r in range(s)]

    prob += pulp.lpSum(w[r] * Dy[r] for r in range(s))

    for i in range(m):
        prob += (pulp.lpSum(Lam[j] * X[j, i] for j in range(n))
                 <= theta * (x_o[i] + dx[i]))
    for r in range(s):
        prob += (pulp.lpSum(Lam[j] * Y[j, r] for j in range(n))
                 >= y_o[r] + Dy[r])

    _add_rts_constraint(prob, Lam, rts)

    status = solve_lp(prob, solver=solver)
    status_str = pulp.LpStatus[status]
    if status_str != "Optimal":
        return {"status": status_str, "feasible": False,
                "target_efficiency": theta,
                "delta_inputs": dx}

    delta_y = np.array([float(pulp.value(Dy[r]) or 0.0) for r in range(s)])
    lam = np.array([float(pulp.value(Lam[j]) or 0.0) for j in range(n)])
    return {
        "status":            status_str,
        "feasible":          True,
        "target_efficiency": theta,
        "delta_inputs":      dx,
        "delta_outputs":     delta_y,
        "new_inputs":        x_o + dx,
        "new_outputs":       y_o + delta_y,
        "lambdas":           lam,
    }


# ---------------------------------------------------------------------------
# Convenience: target absolute output level
# ---------------------------------------------------------------------------
def inverse_target_outputs(inputs, outputs, dmu_index: int,
                             target_outputs,
                             *,
                             target_efficiency: Optional[float] = None,
                             rts: str = "vrs",
                             weights: Optional[Sequence[float]] = None,
                             solver: Optional[str] = None) -> Dict[str, Any]:
    """Variant of :func:`inverse_input_change` where you specify the *desired
    absolute output level* rather than the change.

    For example, target_outputs = [1000, 500] means "we want the DMU to
    produce 1000 of output 1 and 500 of output 2; what min input change
    is needed?".
    """
    Y = _as_2d(outputs, "outputs")
    y_o = Y[dmu_index]
    target = np.asarray(target_outputs, float).reshape(-1)
    if target.shape[0] != Y.shape[1]:
        raise ValueError(f"target_outputs must have length s={Y.shape[1]}.")
    delta = target - y_o
    if (delta < 0).any():
        # We can still solve; the LP just allows arbitrary lambda combos
        # to dominate the (lower) target. Warn caller via a flag.
        pass
    return inverse_input_change(inputs, outputs, dmu_index, delta,
                                  target_efficiency=target_efficiency,
                                  rts=rts, weights=weights, solver=solver)


__all__ = ["inverse_input_change", "inverse_output_change",
           "inverse_target_outputs"]
