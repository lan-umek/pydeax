"""Common Set of Weights (CSW) DEA models.

Standard DEA gives every DMU its own optimal weight vector, which makes
ranking awkward (each DMU is evaluated under conditions most favourable
to itself) and arguably "unfair". CSW methods find one set of input/
output weights ``(v, u)`` shared by all DMUs and then score every DMU
against those.

Two algorithms are provided:

* :func:`csw_aggregate` - single LP that maximises the efficiency of
  the *aggregate* (sum) DMU under the constraint that every DMU is
  efficient or below. Equivalent (up to scaling) to the Liu & Peng
  (2008) "min sum of deviations" formulation.

* :func:`csw_max_min` - Roll, Cook & Golany (1991): find weights that
  maximise the smallest DMU efficiency. Solved via bisection on alpha:
  for each candidate alpha, check feasibility of an LP that forces
  every DMU's efficiency into [alpha, 1].

Both models return common weights ``v`` (length m) and ``u`` (length s)
plus an efficiency vector computed as
``theta_j = (u . y_j) / (v . x_j)``.

References
----------
Roll, Y., Cook, W.D. & Golany, B. (1991). Controlling factor weights
in data envelopment analysis. *IIE Transactions* 23, 2-9.

Cook, W.D., Roll, Y. & Kazakov, A. (1990). A DEA model for measuring
the relative efficiency of highway maintenance patrols. *INFOR* 28,
113-124.

Liu, F. & Peng, H. (2008). Ranking of units on the DEA frontier with
common weights. *Computers & Operations Research* 35, 1624-1637.
"""
from __future__ import annotations
import warnings
from typing import Optional, Sequence, Dict, Any, Tuple
import numpy as np
import pulp

from .._lp import solve_lp
from .._utils import _as_2d, default_names


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _column_scale(X: np.ndarray, Y: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise mean rescaling.

    CSW LP becomes ill-conditioned when input/output magnitudes span
    many orders (e.g. floor area in m^2 vs FTE staff). Scaling each
    column to mean=1 lets the LP solver hit its tolerance in *relative*
    rather than absolute terms. CSW efficiency is units-invariant, so
    the answer in the original space is identical -- we just back-
    transform the weights at the end.

    Returns (X_scaled, Y_scaled, x_mean, y_mean).
    """
    x_mean = X.mean(axis=0)
    y_mean = Y.mean(axis=0)
    # Avoid division by zero for all-zero columns (pathological input)
    x_mean = np.where(np.abs(x_mean) < 1e-12, 1.0, x_mean)
    y_mean = np.where(np.abs(y_mean) < 1e-12, 1.0, y_mean)
    return X / x_mean, Y / y_mean, x_mean, y_mean


def _post_clip_and_warn(eff: np.ndarray, model_name: str,
                          tol: float = 1e-3) -> np.ndarray:
    """Defensive: clip efficiencies to [0, 1] and warn on big drift.

    By theory CSW efficiency is in (0, 1]. A large positive violation
    (> tol) indicates the LP solver is hitting its tolerance limit on
    a poorly conditioned problem; we report it so callers know the
    solution is approximate.
    """
    max_eff = float(eff.max()) if eff.size else 0.0
    if max_eff > 1 + tol:
        warnings.warn(
            f"{model_name}: max efficiency {max_eff:.6f} exceeds 1 by "
            f"{(max_eff - 1) * 100:.2f}%. This indicates LP solver "
            f"tolerance was reached on a poorly conditioned problem; "
            f"clipping to 1.0. Consider normalising your data or "
            f"using a different solver.",
            RuntimeWarning, stacklevel=3)
    return np.minimum(eff, 1.0)


# ---------------------------------------------------------------------------
# Aggregate / Liu-Peng CSW (single LP)
# ---------------------------------------------------------------------------
def csw_aggregate(inputs, outputs, *, eps: float = 1e-6,
                    dmu_names: Optional[Sequence[str]] = None,
                    solver: Optional[str] = None) -> Dict[str, Any]:
    """Common-weights LP that maximises the *aggregate* efficiency.

    Solves

        max  sum_r u_r * sum_j y_rj
        s.t. sum_i v_i * sum_j x_ij = 1                          (normalisation)
             sum_r u_r * y_rj <= sum_i v_i * x_ij  for all j     (each DMU <= 1)
             u_r, v_i >= eps

    The optimal objective equals the efficiency of the aggregate DMU
    ``(Sum_j x_j, Sum_j y_j)`` and is also the largest weighted average
    efficiency achievable under common weights. After solving, each
    DMU's CSW efficiency is computed as ``(u . y_j) / (v . x_j)``.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    if Y.shape[0] != n:
        raise ValueError("inputs and outputs must have the same n rows.")

    # Solve the LP in column-rescaled space for numerical stability;
    # CSW is units-invariant so back-transformed weights give identical
    # efficiencies in the original units.
    Xs, Ys, x_mean, y_mean = _column_scale(X, Y)
    agg_xs = Xs.sum(axis=0)
    agg_ys = Ys.sum(axis=0)

    prob = pulp.LpProblem("CSW_aggregate", pulp.LpMaximize)
    u = [pulp.LpVariable(f"u_{r}", lowBound=eps) for r in range(s)]
    v = [pulp.LpVariable(f"v_{i}", lowBound=eps) for i in range(m)]

    prob += pulp.lpSum(u[r] * agg_ys[r] for r in range(s))

    prob += pulp.lpSum(v[i] * agg_xs[i] for i in range(m)) == 1

    for j in range(n):
        prob += (pulp.lpSum(u[r] * Ys[j, r] for r in range(s))
                 <= pulp.lpSum(v[i] * Xs[j, i] for i in range(m)))

    status = solve_lp(prob, solver=solver)
    status_str = pulp.LpStatus[status]
    if status_str != "Optimal":
        return {"feasible": False, "status": status_str}

    u_scaled = np.array([float(pulp.value(u[r]) or 0.0) for r in range(s)])
    v_scaled = np.array([float(pulp.value(v[i]) or 0.0) for i in range(m)])
    # Back-transform: u_orig[r] = u_scaled[r] / y_mean[r]
    u_val = u_scaled / y_mean
    v_val = v_scaled / x_mean
    eff = np.array([(Y[j] @ u_val) / (X[j] @ v_val) for j in range(n)])
    eff = _post_clip_and_warn(eff, "csw_aggregate")

    return {
        "feasible":         True,
        "status":           status_str,
        "model":            "CSW (aggregate / Liu-Peng)",
        "weights_input":    v_val,
        "weights_output":   u_val,
        "efficiency":       eff,
        "agg_efficiency":   float(pulp.value(prob.objective) or 0.0),
        "rank":             np.argsort(-eff).argsort() + 1,  # 1 = best
        "dmu_names":        (list(dmu_names) if dmu_names is not None
                              else default_names(n)),
    }


# ---------------------------------------------------------------------------
# Roll, Cook & Golany 1991 maxmin CSW (bisection)
# ---------------------------------------------------------------------------
def csw_max_min(inputs, outputs, *, eps: float = 1e-6,
                  tol: float = 1e-5, max_iter: int = 60,
                  dmu_names: Optional[Sequence[str]] = None,
                  solver: Optional[str] = None) -> Dict[str, Any]:
    """Common weights that maximise the smallest DMU efficiency.

    Solves the bilevel problem

        max  alpha
        s.t. alpha <= theta_j(u, v)  for all j
             theta_j(u, v) <= 1      for all j
             u, v >= eps

    via bisection on ``alpha``. For each candidate the inner LP is

        find u, v >= eps such that
             sum_r u_r y_rj >= alpha * sum_i v_i x_ij  for all j
             sum_r u_r y_rj <= sum_i v_i x_ij           for all j
             linear normalisation

    The largest feasible alpha is the maxmin common-weight efficiency.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    # Solve the inner LP in column-rescaled space (see _column_scale
    # docstring for the units-invariance argument).
    Xs, Ys, x_mean, y_mean = _column_scale(X, Y)
    agg_xs = Xs.sum(axis=0)
    agg_ys = Ys.sum(axis=0)

    def _solve(alpha: float):
        prob = pulp.LpProblem("CSW_maxmin", pulp.LpMinimize)
        u = [pulp.LpVariable(f"u_{r}", lowBound=eps) for r in range(s)]
        v = [pulp.LpVariable(f"v_{i}", lowBound=eps) for i in range(m)]
        prob += 0
        for j in range(n):
            prob += (pulp.lpSum(u[r] * Ys[j, r] for r in range(s))
                     >= alpha * pulp.lpSum(v[i] * Xs[j, i] for i in range(m)))
            prob += (pulp.lpSum(u[r] * Ys[j, r] for r in range(s))
                     <= pulp.lpSum(v[i] * Xs[j, i] for i in range(m)))
        prob += (pulp.lpSum(v[i] * agg_xs[i] for i in range(m))
                 + pulp.lpSum(u[r] * agg_ys[r] for r in range(s))) == 1
        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            return None, None
        u_s = np.array([float(pulp.value(u[r]) or 0.0) for r in range(s)])
        v_s = np.array([float(pulp.value(v[i]) or 0.0) for i in range(m)])
        return u_s, v_s

    lo, hi = 0.0, 1.0
    best_u, best_v, best_alpha = None, None, 0.0
    u0, v0 = _solve(0.0)
    if u0 is not None:
        best_u, best_v, best_alpha = u0, v0, 0.0
    for _ in range(max_iter):
        if hi - lo < tol:
            break
        mid = 0.5 * (lo + hi)
        u_m, v_m = _solve(mid)
        if u_m is not None:
            lo = mid
            best_u, best_v, best_alpha = u_m, v_m, mid
        else:
            hi = mid

    if best_u is None:
        return {"feasible": False, "status": "no feasible alpha found"}

    # Back-transform weights to the original units
    u_val = best_u / y_mean
    v_val = best_v / x_mean
    eff = np.array([(Y[j] @ u_val) / (X[j] @ v_val) for j in range(n)])
    eff = _post_clip_and_warn(eff, "csw_max_min")
    return {
        "feasible":         True,
        "status":           "Optimal",
        "model":            "CSW (Roll-Cook-Golany maxmin)",
        "weights_input":    v_val,
        "weights_output":   u_val,
        "efficiency":       eff,
        "alpha":            best_alpha,
        "min_efficiency":   float(eff.min()),
        "rank":             np.argsort(-eff).argsort() + 1,
        "dmu_names":        (list(dmu_names) if dmu_names is not None
                              else default_names(n)),
    }


__all__ = ["csw_aggregate", "csw_max_min"]
