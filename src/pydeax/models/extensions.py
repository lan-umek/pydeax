"""Classical DEA extensions: Andersen-Petersen, Kao-Hung CSW, dual
(pessimistic) frontier, cone-ratio and Banker-Morey categorical inputs.

These are *small* additions to the existing model family - each fits in
~50 lines because they modify only one or two LP constraints relative
to standard CCR/BCC.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any, List
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import _as_2d, default_names, names_from


# ---------------------------------------------------------------------------
# Andersen-Petersen 1993 - radial super-efficiency (CCR style)
# ---------------------------------------------------------------------------
def super_efficiency_ap(inputs, outputs, *,
                          rts: str = "crs",
                          orientation: str = "input",
                          dmu_names: Optional[Sequence[str]] = None,
                          input_names: Optional[Sequence[str]] = None,
                          output_names: Optional[Sequence[str]] = None,
                          solver: Optional[str] = None) -> DEAResult:
    """Andersen-Petersen (1993) radial super-efficiency.

    Like CCR/BCC, but DMU o is removed from its own reference set, so
    previously-efficient DMUs receive theta > 1 and can be ranked.
    Infeasibility flags are recorded in ``extra['feasible']``.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    s = Y.shape[1]
    eff = np.full(n, np.nan)
    feasible = np.zeros(n, dtype=bool)
    lam = np.zeros((n, n))

    for o in range(n):
        x_o = X[o]; y_o = Y[o]
        peers = [j for j in range(n) if j != o]
        Xp = X[peers]; Yp = Y[peers]
        prob = pulp.LpProblem(f"sap_{o}",
                                pulp.LpMinimize if orientation == "input"
                                else pulp.LpMaximize)
        if orientation == "input":
            theta = pulp.LpVariable("th"); prob += theta
        else:
            phi = pulp.LpVariable("phi"); prob += phi
        L = [pulp.LpVariable(f"L_{j}", lowBound=0)
             for j in range(len(peers))]
        if orientation == "input":
            for i in range(m):
                prob += (pulp.lpSum(L[k] * Xp[k, i] for k in range(len(peers)))
                          <= theta * x_o[i])
            for r in range(s):
                prob += (pulp.lpSum(L[k] * Yp[k, r] for k in range(len(peers)))
                          >= y_o[r])
        else:
            for i in range(m):
                prob += (pulp.lpSum(L[k] * Xp[k, i] for k in range(len(peers)))
                          <= x_o[i])
            for r in range(s):
                prob += (pulp.lpSum(L[k] * Yp[k, r] for k in range(len(peers)))
                          >= phi * y_o[r])
        if rts == "vrs":
            prob += pulp.lpSum(L) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(L) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(L) >= 1

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            continue
        feasible[o] = True
        if orientation == "input":
            eff[o] = float(pulp.value(theta) or 0.0)
        else:
            eff[o] = float(pulp.value(phi) or 0.0)
        for k, j in enumerate(peers):
            lam[o, j] = float(pulp.value(L[k]) or 0.0)

    res = DEAResult(
        efficiency=eff, lambdas=lam,
        model=f"super-AP-{orientation}-{rts.upper()}",
        orientation=orientation,
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    res.extra = {"feasible": feasible}
    return res


# ---------------------------------------------------------------------------
# Kao-Hung 2005 - common set of weights via L_p compromise to ideal
# ---------------------------------------------------------------------------
def csw_compromise(inputs, outputs, *,
                     p: float = 2.0, eps: float = 1e-6,
                     dmu_names: Optional[Sequence[str]] = None,
                     solver: Optional[str] = None) -> Dict[str, Any]:
    """Kao & Hung (2005) compromise CSW.

    Solve standard CCR per DMU to get ideal scores theta_o*. Then find a
    single (u, v) minimising the L_p distance from the achieved
    theta_o(u, v) to theta_o*.

    For p = 1 the LP is linear (we solve that here with min-sum
    deviations); for p = 2 we approximate via weighted L_1 with weights
    proportional to the squared CCR scores. This avoids a full QP and
    keeps everything LP-solvable.
    """
    from .radial import ccr
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    s = Y.shape[1]
    ideal = ccr(X, Y, orientation="input").efficiency

    prob = pulp.LpProblem("csw_compromise", pulp.LpMinimize)
    u = [pulp.LpVariable(f"u_{r}", lowBound=eps) for r in range(s)]
    v = [pulp.LpVariable(f"v_{i}", lowBound=eps) for i in range(m)]
    d = [pulp.LpVariable(f"d_{j}", lowBound=0) for j in range(n)]

    weights = ideal ** p if p > 1 else np.ones(n)
    prob += pulp.lpSum(weights[j] * d[j] for j in range(n))

    # Normalisation: aggregate input weight = 1
    agg_x = X.sum(axis=0); agg_y = Y.sum(axis=0)
    prob += pulp.lpSum(v[i] * agg_x[i] for i in range(m)) == 1

    # Each DMU's deviation: d_j >= |Sum u y_j - theta_j* * Sum v x_j|
    for j in range(n):
        Uy = pulp.lpSum(u[r] * Y[j, r] for r in range(s))
        Vx = pulp.lpSum(v[i] * X[j, i] for i in range(m))
        prob += Uy - ideal[j] * Vx <= d[j]
        prob += -(Uy - ideal[j] * Vx) <= d[j]
        # And efficiency <= 1 (Uy <= Vx)
        prob += Uy - Vx <= 0

    status = solve_lp(prob, solver=solver)
    if pulp.LpStatus[status] != "Optimal":
        return {"feasible": False, "status": pulp.LpStatus[status]}

    u_val = np.array([float(pulp.value(u[r]) or 0.0) for r in range(s)])
    v_val = np.array([float(pulp.value(v[i]) or 0.0) for i in range(m)])
    eff = np.array([(Y[j] @ u_val) / (X[j] @ v_val) for j in range(n)])
    return {
        "feasible":         True,
        "model":            f"CSW-compromise (p={p})",
        "weights_input":    v_val,
        "weights_output":   u_val,
        "efficiency":       eff,
        "ideal":            ideal,
        "rank":             np.argsort(-eff).argsort() + 1,
        "dmu_names":        (list(dmu_names) if dmu_names is not None
                              else default_names(n)),
    }


# ---------------------------------------------------------------------------
# Dual / pessimistic frontier
# ---------------------------------------------------------------------------
def dual_frontier(inputs, outputs, *,
                    rts: str = "crs",
                    dmu_names: Optional[Sequence[str]] = None,
                    input_names: Optional[Sequence[str]] = None,
                    output_names: Optional[Sequence[str]] = None,
                    solver: Optional[str] = None) -> DEAResult:
    """Pessimistic ("anti") DEA: distance to the *worst-practice*
    frontier instead of the best-practice one.

    For input orientation, we *maximise* theta such that the DMU's
    inputs (scaled up by theta) are still no worse than peers can do
    while producing at most the DMU's outputs. Anti-efficiency >= 1.

        max theta
        s.t. Sum_j lambda_j x_j  >=  theta * x_o
             Sum_j lambda_j y_j  <=  y_o
             lambda >= 0   (with RTS constraints)

    Useful for double-frontier analysis: each DMU has both an
    optimistic (CCR / BCC) and a pessimistic (this) score; the spread
    indicates ranking robustness.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    s = Y.shape[1]
    eff = np.full(n, np.nan)
    lam = np.zeros((n, n))

    for o in range(n):
        x_o = X[o]; y_o = Y[o]
        prob = pulp.LpProblem(f"dual_{o}", pulp.LpMaximize)
        theta = pulp.LpVariable("th")
        L = [pulp.LpVariable(f"L_{j}", lowBound=0) for j in range(n)]
        prob += theta
        for i in range(m):
            prob += (pulp.lpSum(L[j] * X[j, i] for j in range(n))
                     >= theta * x_o[i])
        for r in range(s):
            prob += (pulp.lpSum(L[j] * Y[j, r] for j in range(n))
                     <= y_o[r])
        if rts == "vrs":
            prob += pulp.lpSum(L) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(L) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(L) >= 1

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            continue
        eff[o] = float(pulp.value(theta) or 0.0)
        for j in range(n):
            lam[o, j] = float(pulp.value(L[j]) or 0.0)

    res = DEAResult(
        efficiency=eff, lambdas=lam,
        model=f"dual-frontier-{rts.upper()}",
        orientation="input",
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    return res


# ---------------------------------------------------------------------------
# Cone-ratio DEA (assurance regions)
# ---------------------------------------------------------------------------
def cone_ratio_ccr(inputs, outputs, *,
                     u_bounds: Optional[Sequence[Sequence[float]]] = None,
                     v_bounds: Optional[Sequence[Sequence[float]]] = None,
                     orientation: str = "input",
                     dmu_names: Optional[Sequence[str]] = None,
                     input_names: Optional[Sequence[str]] = None,
                     output_names: Optional[Sequence[str]] = None,
                     solver: Optional[str] = None) -> DEAResult:
    """CCR with assurance-region (cone-ratio) constraints on weights.

    ``u_bounds``: list of (lo, hi) pairs (length s) for relative output
    weight ratios u_r / u_1. Use None or (None, None) to leave free.
    Same for ``v_bounds`` on input weights v_i / v_1.

    Standard use: enforce that one input is at least 50% of total
    weight, etc. Mitigates DEA's freedom to set weights to extremes.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    s = Y.shape[1]
    eff = np.full(n, np.nan)

    for o in range(n):
        x_o = X[o]; y_o = Y[o]
        prob = pulp.LpProblem(f"cone_{o}", pulp.LpMaximize
                                if orientation == "input" else pulp.LpMinimize)
        u = [pulp.LpVariable(f"u_{r}", lowBound=1e-6) for r in range(s)]
        v = [pulp.LpVariable(f"v_{i}", lowBound=1e-6) for i in range(m)]
        if orientation == "input":
            prob += pulp.lpSum(u[r] * y_o[r] for r in range(s))
            prob += pulp.lpSum(v[i] * x_o[i] for i in range(m)) == 1
            for j in range(n):
                prob += (pulp.lpSum(u[r] * Y[j, r] for r in range(s))
                          - pulp.lpSum(v[i] * X[j, i] for i in range(m))
                          <= 0)
        else:
            prob += pulp.lpSum(v[i] * x_o[i] for i in range(m))
            prob += pulp.lpSum(u[r] * y_o[r] for r in range(s)) == 1
            for j in range(n):
                prob += (pulp.lpSum(v[i] * X[j, i] for i in range(m))
                          - pulp.lpSum(u[r] * Y[j, r] for r in range(s))
                          >= 0)

        # Cone-ratio constraints on output weights (relative to u_1)
        if u_bounds is not None:
            for r, (lo, hi) in enumerate(u_bounds):
                if r == 0: continue
                if lo is not None:
                    prob += u[r] - lo * u[0] >= 0
                if hi is not None:
                    prob += u[r] - hi * u[0] <= 0
        if v_bounds is not None:
            for i, (lo, hi) in enumerate(v_bounds):
                if i == 0: continue
                if lo is not None:
                    prob += v[i] - lo * v[0] >= 0
                if hi is not None:
                    prob += v[i] - hi * v[0] <= 0

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            continue
        eff[o] = float(pulp.value(prob.objective) or 0.0)

    res = DEAResult(
        efficiency=eff,
        model=f"cone-ratio-{orientation}",
        orientation=orientation,
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    return res


# ---------------------------------------------------------------------------
# Banker-Morey 1986 - categorical inputs
# ---------------------------------------------------------------------------
def categorical_dea(inputs, outputs, categories, *,
                      orientation: str = "input",
                      dmu_names: Optional[Sequence[str]] = None,
                      input_names: Optional[Sequence[str]] = None,
                      output_names: Optional[Sequence[str]] = None,
                      solver: Optional[str] = None) -> DEAResult:
    """Banker-Morey (1986) categorical DEA.

    Each DMU has a non-discretionary categorical attribute (e.g. urban
    / rural). DMU o is evaluated only against peers in the *same or
    less favourable* category, where higher integer = more favourable.
    This prevents unfairly comparing rural hospital to urban one.

    ``categories``: array-like of length n with integer-encoded
    categories (0 = least favourable, K-1 = most favourable).
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    s = Y.shape[1]
    cat = np.asarray(categories).reshape(-1)
    if cat.shape[0] != n:
        raise ValueError(f"categories length {cat.shape[0]} != n={n}")

    eff = np.full(n, np.nan)
    lam = np.zeros((n, n))

    for o in range(n):
        # Reference set: only peers with category <= category[o]
        peers = [j for j in range(n) if cat[j] <= cat[o]]
        Xp = X[peers]; Yp = Y[peers]
        x_o = X[o]; y_o = Y[o]
        prob = pulp.LpProblem(f"cat_{o}",
                                pulp.LpMinimize if orientation == "input"
                                else pulp.LpMaximize)
        if orientation == "input":
            theta = pulp.LpVariable("th"); prob += theta
        else:
            phi = pulp.LpVariable("phi"); prob += phi
        L = [pulp.LpVariable(f"L_{j}", lowBound=0)
             for j in range(len(peers))]
        if orientation == "input":
            for i in range(m):
                prob += (pulp.lpSum(L[k] * Xp[k, i] for k in range(len(peers)))
                          <= theta * x_o[i])
            for r in range(s):
                prob += (pulp.lpSum(L[k] * Yp[k, r] for k in range(len(peers)))
                          >= y_o[r])
        else:
            for i in range(m):
                prob += (pulp.lpSum(L[k] * Xp[k, i] for k in range(len(peers)))
                          <= x_o[i])
            for r in range(s):
                prob += (pulp.lpSum(L[k] * Yp[k, r] for k in range(len(peers)))
                          >= phi * y_o[r])

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            continue
        if orientation == "input":
            eff[o] = float(pulp.value(theta) or 0.0)
        else:
            eff[o] = float(pulp.value(phi) or 0.0)
        for k, j in enumerate(peers):
            lam[o, j] = float(pulp.value(L[k]) or 0.0)

    res = DEAResult(
        efficiency=eff, lambdas=lam,
        model=f"categorical-DEA-{orientation}",
        orientation=orientation,
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    res.extra = {"categories": cat}
    return res


__all__ = ["super_efficiency_ap", "csw_compromise",
           "dual_frontier", "cone_ratio_ccr", "categorical_dea"]
