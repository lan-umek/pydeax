"""Goal Programming DEA (GP-DEA / GoDEA).

The user specifies aspiration targets for inputs and/or outputs;
GP-DEA finds the point in the Production Possibility Set (PPS)
closest to those targets in the weighted L1 sense.

Formulation (per DMU or for an arbitrary target):

    min  sum_i [w_x_i^+ * d_x_i^+ + w_x_i^- * d_x_i^-]
       + sum_r [w_y_r^+ * d_y_r^+ + w_y_r^- * d_y_r^-]

    s.t. sum_j lambda_j * x_ji - d_x_i^+ + d_x_i^- = g_x_i   for all i
         sum_j lambda_j * y_jr - d_y_r^+ + d_y_r^- = g_y_r   for all r
         sum_j lambda_j = 1   (VRS, optional)
         lambda_j >= 0,  d^+ >= 0, d^- >= 0

The achieved point is ``x* = Lambda X``, ``y* = Lambda Y``. The
deviations split into overshoot (``d^+``) and undershoot (``d^-``)
relative to the goal. Setting only ``input_penalty="over"`` and
``output_penalty="under"`` reproduces the classic interpretation:
"don't use more inputs than target, don't produce less output than
target".

References
----------
Athanassopoulos, A.D. (1995). Goal Programming and Data Envelopment
Analysis (GoDEA) for target-based multi-level planning. *European
Journal of Operational Research* 87, 535-550.

Athanassopoulos, A.D. (1996). Assessing the comparative spatial
disadvantage of regions in the European Union using non-radial DEA
methods. *European Journal of Operational Research* 94, 439-452.

Joro, T., Korhonen, P. & Wallenius, J. (1998). Structural comparison
of data envelopment analysis and multiple objective linear programming.
*Management Science* 44, 962-970.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any
import numpy as np
import pulp

from .._lp import solve_lp
from .._utils import _as_2d


_PENALTY_TO_WEIGHTS = {
    "over":  (1.0, 0.0),   # penalize overshoot only
    "under": (0.0, 1.0),   # penalize undershoot only
    "both":  (1.0, 1.0),   # symmetric
    "none":  (0.0, 0.0),   # free dimension
}


def _resolve_dir_weights(direction: str, n: int):
    if direction not in _PENALTY_TO_WEIGHTS:
        raise ValueError(
            f"penalty must be one of {list(_PENALTY_TO_WEIGHTS)}; "
            f"got {direction!r}.")
    w_plus, w_minus = _PENALTY_TO_WEIGHTS[direction]
    return np.full(n, w_plus), np.full(n, w_minus)


def _add_rts(prob, Lam, rts: str):
    if rts == "vrs":
        prob += pulp.lpSum(Lam) == 1
    elif rts == "nirs":
        prob += pulp.lpSum(Lam) <= 1
    elif rts == "ndrs":
        prob += pulp.lpSum(Lam) >= 1
    elif rts != "crs":
        raise ValueError(f"Unknown RTS '{rts}'.")


def goal_programming_dea(inputs, outputs,
                            target_inputs, target_outputs, *,
                            input_penalty: str = "over",
                            output_penalty: str = "under",
                            weights_input: Optional[Sequence[float]] = None,
                            weights_output: Optional[Sequence[float]] = None,
                            rts: str = "vrs",
                            solver: Optional[str] = None
                            ) -> Dict[str, Any]:
    """Find the production-possibility point closest to a goal.

    Parameters
    ----------
    inputs, outputs : array-like
        n x m and n x s production data defining the PPS.
    target_inputs, target_outputs : array-like
        Goal vectors of length m and s.
    input_penalty, output_penalty : str
        ``"over"`` (default for input), ``"under"`` (default for output),
        ``"both"``, or ``"none"``. Selects which deviation direction is
        penalised in the objective.
    weights_input, weights_output : sequence, optional
        Per-dimension weights for the penalised deviation. Default
        uniform. Used as multipliers on the (over/under) base weights.
    rts : {'crs', 'vrs', 'nirs', 'ndrs'}
    solver : str, optional

    Returns
    -------
    dict with keys
        ``feasible``, ``status``,
        ``achieved_inputs``, ``achieved_outputs`` (Lambda X / Y),
        ``input_overshoot``, ``input_undershoot``,
        ``output_overshoot``, ``output_undershoot``,
        ``total_deviation`` (the LP objective value),
        ``lambdas``,
        ``target_inputs``, ``target_outputs`` (echoed).
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    g_x = np.asarray(target_inputs, float).reshape(-1)
    g_y = np.asarray(target_outputs, float).reshape(-1)
    if g_x.shape[0] != m:
        raise ValueError(f"target_inputs must have length m={m}.")
    if g_y.shape[0] != s:
        raise ValueError(f"target_outputs must have length s={s}.")

    w_x_plus, w_x_minus = _resolve_dir_weights(input_penalty, m)
    w_y_plus, w_y_minus = _resolve_dir_weights(output_penalty, s)

    if weights_input is not None:
        wi = np.asarray(weights_input, float).reshape(-1)
        if wi.shape[0] != m:
            raise ValueError(f"weights_input must have length m={m}.")
        w_x_plus *= wi; w_x_minus *= wi
    if weights_output is not None:
        wo = np.asarray(weights_output, float).reshape(-1)
        if wo.shape[0] != s:
            raise ValueError(f"weights_output must have length s={s}.")
        w_y_plus *= wo; w_y_minus *= wo

    prob = pulp.LpProblem("GP_DEA", pulp.LpMinimize)
    Lam = [pulp.LpVariable(f"L_{j}", lowBound=0) for j in range(n)]
    Dxp = [pulp.LpVariable(f"Dxp_{i}", lowBound=0) for i in range(m)]
    Dxm = [pulp.LpVariable(f"Dxm_{i}", lowBound=0) for i in range(m)]
    Dyp = [pulp.LpVariable(f"Dyp_{r}", lowBound=0) for r in range(s)]
    Dym = [pulp.LpVariable(f"Dym_{r}", lowBound=0) for r in range(s)]

    obj = (pulp.lpSum(w_x_plus[i] * Dxp[i] for i in range(m))
           + pulp.lpSum(w_x_minus[i] * Dxm[i] for i in range(m))
           + pulp.lpSum(w_y_plus[r] * Dyp[r] for r in range(s))
           + pulp.lpSum(w_y_minus[r] * Dym[r] for r in range(s)))
    prob += obj

    # Lambda X - d^+ + d^- = g  -> achieves x* = Lambda X = g + d^+ - d^-
    for i in range(m):
        prob += (pulp.lpSum(Lam[j] * X[j, i] for j in range(n))
                 - Dxp[i] + Dxm[i] == g_x[i])
    for r in range(s):
        prob += (pulp.lpSum(Lam[j] * Y[j, r] for j in range(n))
                 - Dyp[r] + Dym[r] == g_y[r])

    _add_rts(prob, Lam, rts)

    status = solve_lp(prob, solver=solver)
    status_str = pulp.LpStatus[status]
    if status_str != "Optimal":
        return {"feasible": False, "status": status_str}

    lam = np.array([float(pulp.value(Lam[j]) or 0.0) for j in range(n)])
    dxp = np.array([float(pulp.value(Dxp[i]) or 0.0) for i in range(m)])
    dxm = np.array([float(pulp.value(Dxm[i]) or 0.0) for i in range(m)])
    dyp = np.array([float(pulp.value(Dyp[r]) or 0.0) for r in range(s)])
    dym = np.array([float(pulp.value(Dym[r]) or 0.0) for r in range(s)])
    achieved_x = lam @ X
    achieved_y = lam @ Y
    return {
        "feasible":           True,
        "status":             status_str,
        "achieved_inputs":    achieved_x,
        "achieved_outputs":   achieved_y,
        "input_overshoot":    dxp,
        "input_undershoot":   dxm,
        "output_overshoot":   dyp,
        "output_undershoot":  dym,
        "total_deviation":    float(pulp.value(prob.objective) or 0.0),
        "lambdas":            lam,
        "target_inputs":      g_x,
        "target_outputs":     g_y,
        "rts":                rts,
    }


def goal_programming_dea_panel(inputs, outputs,
                                  target_inputs, target_outputs, *,
                                  input_penalty: str = "over",
                                  output_penalty: str = "under",
                                  weights_input: Optional[Sequence[float]] = None,
                                  weights_output: Optional[Sequence[float]] = None,
                                  rts: str = "vrs",
                                  solver: Optional[str] = None
                                  ) -> Dict[str, Any]:
    """Run :func:`goal_programming_dea` once per DMU (per-row targets).

    ``target_inputs`` / ``target_outputs`` may be:

    * 1-D (length m / length s): same target for every DMU;
    * 2-D (n x m / n x s): per-DMU targets.

    Returns aggregate matrices: each row is one DMU's GP-DEA result.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape

    G_x = np.asarray(target_inputs, float)
    G_y = np.asarray(target_outputs, float)
    if G_x.ndim == 1:
        G_x = np.broadcast_to(G_x, (n, m)).copy()
    if G_y.ndim == 1:
        G_y = np.broadcast_to(G_y, (n, s)).copy()
    if G_x.shape != (n, m):
        raise ValueError(f"target_inputs must be (m,) or (n,m); got {G_x.shape}.")
    if G_y.shape != (n, s):
        raise ValueError(f"target_outputs must be (s,) or (n,s); got {G_y.shape}.")

    achieved_X = np.zeros((n, m))
    achieved_Y = np.zeros((n, s))
    Dxp = np.zeros((n, m)); Dxm = np.zeros((n, m))
    Dyp = np.zeros((n, s)); Dym = np.zeros((n, s))
    total_dev = np.zeros(n)
    lambdas = np.zeros((n, n))
    feasible = np.ones(n, dtype=bool)

    for o in range(n):
        r = goal_programming_dea(X, Y, G_x[o], G_y[o],
                                    input_penalty=input_penalty,
                                    output_penalty=output_penalty,
                                    weights_input=weights_input,
                                    weights_output=weights_output,
                                    rts=rts, solver=solver)
        if not r["feasible"]:
            feasible[o] = False; continue
        achieved_X[o] = r["achieved_inputs"]
        achieved_Y[o] = r["achieved_outputs"]
        Dxp[o] = r["input_overshoot"]
        Dxm[o] = r["input_undershoot"]
        Dyp[o] = r["output_overshoot"]
        Dym[o] = r["output_undershoot"]
        total_dev[o] = r["total_deviation"]
        lambdas[o] = r["lambdas"]
    return {
        "feasible":           feasible,
        "achieved_inputs":    achieved_X,
        "achieved_outputs":   achieved_Y,
        "input_overshoot":    Dxp,
        "input_undershoot":   Dxm,
        "output_overshoot":   Dyp,
        "output_undershoot":  Dym,
        "total_deviation":    total_dev,
        "lambdas":            lambdas,
        "target_inputs":      G_x,
        "target_outputs":     G_y,
        "rts":                rts,
    }


__all__ = ["goal_programming_dea", "goal_programming_dea_panel"]
