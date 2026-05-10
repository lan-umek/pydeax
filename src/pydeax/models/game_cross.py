"""Game-theoretic DEA: game cross-efficiency and Maverick index.

* :func:`game_cross_efficiency` - Liang, Wu, Cook & Zhu (2008) Nash
  equilibrium cross-efficiency. Removes the multiple-optimum ambiguity
  of standard cross-efficiency by iteratively finding weights that
  satisfy: no DMU can improve its own *and* keep all peers' achieved
  scores unchanged.

* :func:`maverick_index` - Doyle & Green (1994) measure of how much a
  DMU's self-evaluation differs from its peer-evaluation. Large values
  flag DMUs whose own weights are out of line with consensus.

References
----------
Liang, L., Wu, J., Cook, W.D. & Zhu, J. (2008). The DEA game cross-
efficiency model and its Nash equilibrium. *Operations Research* 56,
1278-1288.

Doyle, J.R. & Green, R.H. (1994). Efficiency and cross-efficiency in
DEA: derivations, meanings and uses. *J. of the Operational Research
Society* 45, 567-578.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any
import numpy as np
import pulp

from .._lp import solve_lp
from .._utils import _as_2d
from .radial import ccr


# ---------------------------------------------------------------------------
# Liang-Wu-Cook-Zhu 2008 game cross-efficiency
# ---------------------------------------------------------------------------
def game_cross_efficiency(inputs, outputs, *,
                            eps: float = 1e-6,
                            max_iter: int = 30,
                            tol: float = 1e-5,
                            solver: Optional[str] = None
                            ) -> Dict[str, Any]:
    """Iterative game cross-efficiency (Nash equilibrium).

    Each iteration t:

    For each DMU d, for each DMU j (the rated):
        max  sum_r u_r y_rj
        s.t. sum_i v_i x_ij = 1
             sum_r u_r y_rk - sum_i v_i x_ik <= 0   for all k  (each <= 1)
             sum_r u_r y_rd - alpha_d^(t-1) * sum_i v_i x_id >= 0
             u, v >= eps

    Then update the average for each j across raters d != j.
    Iterate until max change < tol.

    Returns
    -------
    dict
        ``efficiency`` - n-vector of game cross-efficiency scores
        ``ccr_efficiency`` - per-DMU CCR baseline
        ``cross_matrix`` - n x n matrix (rater d, rated j)
        ``iterations`` - actual number of outer iterations
        ``history`` - matrix of (iter+1) x n efficiency vectors
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    if Y.shape[0] != n:
        raise ValueError("inputs and outputs must have the same n rows.")

    # Step 1: own CCR efficiency for each DMU
    ccr_eff = ccr(X, Y, orientation="input").efficiency
    alpha = ccr_eff.copy()  # current target for each DMU
    history = [alpha.copy()]
    cross_matrix = np.zeros((n, n))

    for it in range(max_iter):
        for d in range(n):
            # The constraint: d's own efficiency >= alpha[d]
            target_d = float(alpha[d])
            for j in range(n):
                prob = pulp.LpProblem(f"GCE_{d}_{j}", pulp.LpMaximize)
                u = [pulp.LpVariable(f"u_{r}", lowBound=eps) for r in range(s)]
                v = [pulp.LpVariable(f"v_{i}", lowBound=eps) for i in range(m)]
                prob += pulp.lpSum(u[r] * Y[j, r] for r in range(s))
                # Normalisation: rated DMU j's input value = 1
                prob += pulp.lpSum(v[i] * X[j, i] for i in range(m)) == 1
                # Each DMU efficiency <= 1
                for k in range(n):
                    prob += (pulp.lpSum(u[r] * Y[k, r] for r in range(s))
                             <= pulp.lpSum(v[i] * X[k, i] for i in range(m)))
                # d's self-efficiency >= alpha
                prob += (pulp.lpSum(u[r] * Y[d, r] for r in range(s))
                         >= target_d * pulp.lpSum(v[i] * X[d, i] for i in range(m)))
                status = solve_lp(prob, solver=solver)
                if pulp.LpStatus[status] == "Optimal":
                    cross_matrix[d, j] = float(pulp.value(prob.objective) or 0.0)
                else:
                    cross_matrix[d, j] = np.nan

        # Average peer rating for each j (raters d != j)
        new_alpha = np.zeros(n)
        for j in range(n):
            others = [cross_matrix[d, j] for d in range(n)
                      if d != j and np.isfinite(cross_matrix[d, j])]
            new_alpha[j] = float(np.mean(others)) if others else float(cross_matrix[j, j])

        max_change = float(np.nanmax(np.abs(new_alpha - alpha)))
        alpha = new_alpha
        history.append(alpha.copy())
        if max_change < tol:
            break

    return {
        "efficiency":     alpha,
        "ccr_efficiency": ccr_eff,
        "cross_matrix":   cross_matrix,
        "iterations":     len(history) - 1,
        "history":        np.array(history),
        "tol":            tol,
        "converged":      (len(history) - 1) < max_iter,
    }


# ---------------------------------------------------------------------------
# Maverick index (Doyle & Green 1994)
# ---------------------------------------------------------------------------
def maverick_index(inputs, outputs, *,
                     secondary: str = "benevolent",
                     solver: Optional[str] = None
                     ) -> Dict[str, Any]:
    """Doyle-Green Maverick index.

    For each DMU j:
        M_j = (theta_jj - e_j) / e_j

    where ``theta_jj`` is DMU j's self-rating (CCR efficiency) and
    ``e_j`` is its average peer cross-efficiency. Large positive M_j
    indicates a DMU whose own weights inflate its score relative to
    consensus - a "maverick".

    Uses the existing :func:`pydeax.cross_efficiency` for peer ratings.
    """
    from .cross_efficiency import cross_efficiency
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n = X.shape[0]
    self_eff = ccr(X, Y, orientation="input").efficiency
    xe = cross_efficiency(X, Y, secondary=secondary, solver=solver)
    peer_eff = xe.efficiency
    eps = 1e-12
    maverick = (self_eff - peer_eff) / np.maximum(peer_eff, eps)
    return {
        "maverick":      maverick,
        "self_eff":      self_eff,
        "peer_eff":      peer_eff,
        "rank":          np.argsort(-maverick).argsort() + 1,  # 1 = most maverick
    }


__all__ = ["game_cross_efficiency", "maverick_index"]
