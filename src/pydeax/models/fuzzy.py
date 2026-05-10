"""
Fuzzy DEA via the α-cut method (Kao & Liu 2000).

Each input/output is given as a triangular fuzzy number (l, m, u) and we
compute, for a chosen α ∈ [0, 1], the lower and upper bounds of the
efficiency interval by solving two CCR LPs per DMU:

* **Upper** bound: use the most favourable values for DMU o (lowest
  inputs, highest outputs at the α-cut) and the *least* favourable for
  every other DMU.
* **Lower** bound: vice versa.

The result is an interval [eff_L, eff_U] for each DMU, optionally
defuzzified.
"""

from __future__ import annotations
from typing import Optional, Sequence, List
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult


def _alpha_bounds(triangular, alpha):
    """Convert (n, k, 3) triangular fuzzy numbers to lower/upper at alpha."""
    arr = np.asarray(triangular, float)
    if arr.ndim == 2:
        arr = arr.reshape(arr.shape[0], 1, arr.shape[1])
    if arr.shape[-1] != 3:
        raise ValueError("Each fuzzy number must be (low, modal, high).")
    low = arr[..., 0] + alpha * (arr[..., 1] - arr[..., 0])
    high = arr[..., 2] - alpha * (arr[..., 2] - arr[..., 1])
    return low, high


def _ccr_score(X, Y, o, orientation="input", solver=None):
    n, m = X.shape
    s = Y.shape[1]
    prob = pulp.LpProblem(f"CCR_{o}", pulp.LpMinimize if orientation == "input"
                          else pulp.LpMaximize)
    theta = pulp.LpVariable("theta")
    L = [pulp.LpVariable(f"l_{j}", lowBound=0) for j in range(n)]
    prob += theta
    if orientation == "input":
        for i in range(m):
            prob += pulp.lpSum(L[j] * X[j, i] for j in range(n)) <= theta * X[o, i]
        for r in range(s):
            prob += pulp.lpSum(L[j] * Y[j, r] for j in range(n)) >= Y[o, r]
    else:
        for i in range(m):
            prob += pulp.lpSum(L[j] * X[j, i] for j in range(n)) <= X[o, i]
        for r in range(s):
            prob += pulp.lpSum(L[j] * Y[j, r] for j in range(n)) >= theta * Y[o, r]
    status = solve_lp(prob, solver=solver)
    if pulp.LpStatus[status] != "Optimal":
        return np.nan
    return float(pulp.value(theta))


def fuzzy_alpha_cut(fuzzy_inputs, fuzzy_outputs, *,
                    alpha: float = 0.5, orientation: str = "input",
                    dmu_names: Optional[Sequence[str]] = None,
                    solver: Optional[str] = None) -> DEAResult:
    """Kao–Liu α-cut Fuzzy DEA.

    Parameters
    ----------
    fuzzy_inputs / fuzzy_outputs :
        Either array-like of shape (n, k, 3) — triangular (low, modal, high)
        — or ordinary (n, k) crisp arrays (treated as degenerate fuzzy).
    """
    Xl, Xu = _alpha_bounds(fuzzy_inputs, alpha)
    Yl, Yu = _alpha_bounds(fuzzy_outputs, alpha)
    n = Xl.shape[0]

    eff_L = np.zeros(n)
    eff_U = np.zeros(n)

    for o in range(n):
        # Upper bound: best for DMU o, worst for peers.
        X_for_o_up = Xu.copy(); X_for_o_up[o] = Xl[o]
        Y_for_o_up = Yl.copy(); Y_for_o_up[o] = Yu[o]
        eff_U[o] = _ccr_score(X_for_o_up, Y_for_o_up, o, orientation, solver)

        # Lower bound: worst for DMU o, best for peers.
        X_for_o_lo = Xl.copy(); X_for_o_lo[o] = Xu[o]
        Y_for_o_lo = Yu.copy(); Y_for_o_lo[o] = Yl[o]
        eff_L[o] = _ccr_score(X_for_o_lo, Y_for_o_lo, o, orientation, solver)

    eff_mid = 0.5 * (eff_L + eff_U)
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]
    return DEAResult(
        efficiency=eff_mid, model=f"Fuzzy CCR (α={alpha})",
        orientation=orientation, dmu_names=names,
        extra={"alpha": alpha, "eff_lower": eff_L, "eff_upper": eff_U},
    )


__all__ = ["fuzzy_alpha_cut"]
