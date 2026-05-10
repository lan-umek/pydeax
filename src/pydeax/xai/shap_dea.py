"""
Shapley-value attribution of DEA inefficiency (input-side).

For DMU o, the input-oriented inefficiency is d = 1 - theta_o.  We want to
attribute d among the m inputs (and optionally the s outputs).

We use a simplified, *input-only* attribution scheme: a coalition S of
inputs is allowed to be radially adjusted; inputs outside S are PINNED
to their observed values; outputs are always preserved.

    v(S) = 1 - theta_S
    where theta_S = min theta s.t.
                    sum_j lambda_j x_ij <= theta * x_io   for i in S
                    sum_j lambda_j x_ij <= x_io           for i not in S
                    sum_j lambda_j y_rj >= y_ro           for all r
                    lambda >= 0   (and convexity for VRS)

When `output_side=True` we also include outputs as 'features' that can be
freed (relaxing the >= constraint to >= mu*y_ro for some 0 <= mu <= 1
that captures the contribution of that output to inefficiency).  This is
a heuristic but stays linear.

Shapley values sum to v(N) - v(empty) = inefficiency contribution.
"""

from __future__ import annotations
from typing import Optional, Sequence
import math
import numpy as np
import pandas as pd
import pulp

from .._lp import solve_lp
from .._utils import validate_io


def _coalition_inefficiency_inputs_only(X, Y, o, S_in, rts="crs", solver=None):
    """LP with only inputs in S radially adjustable.  Returns 1 - theta_S."""
    n, m = X.shape
    s = Y.shape[1]
    prob = pulp.LpProblem("shap_dea_in", pulp.LpMinimize)
    theta = pulp.LpVariable("theta", lowBound=0)
    L = [pulp.LpVariable(f"l_{j}", lowBound=0) for j in range(n)]
    prob += theta
    for i in range(m):
        if i in S_in:
            prob += pulp.lpSum(L[j] * X[j, i] for j in range(n)) <= theta * X[o, i]
        else:
            prob += pulp.lpSum(L[j] * X[j, i] for j in range(n)) <= X[o, i]
    for r in range(s):
        prob += pulp.lpSum(L[j] * Y[j, r] for j in range(n)) >= Y[o, r]
    if rts == "vrs":
        prob += pulp.lpSum(L) == 1
    elif rts == "nirs":
        prob += pulp.lpSum(L) <= 1
    elif rts == "ndrs":
        prob += pulp.lpSum(L) >= 1
    status = solve_lp(prob, solver=solver)
    if pulp.LpStatus[status] != "Optimal":
        return 0.0
    th = pulp.value(theta)
    if th is None or th <= 0:
        return 0.0
    return max(0.0, 1.0 - th)


def shap_efficiency(inputs, outputs, *, dmu: int = 0,
                    input_names: Optional[Sequence[str]] = None,
                    output_names: Optional[Sequence[str]] = None,
                    rts: str = "crs",
                    n_samples: int = 200,
                    random_state: Optional[int] = None,
                    solver: Optional[str] = None) -> pd.DataFrame:
    """Shapley attribution of (1 - theta_o) across the m INPUTS.

    Note: this implementation attributes inefficiency to inputs only --
    a clean, well-defined construction that stays in the standard CCR
    LP framework.  Output attribution can be obtained by re-running the
    analysis on the dual (output-oriented) model.
    """
    X, Y = validate_io(inputs, outputs)
    n, m = X.shape
    s = Y.shape[1]
    in_names = list(input_names) if input_names is not None else \
               [f"x{i+1}" for i in range(m)]
    out_names = list(output_names) if output_names is not None else \
                [f"y{r+1}" for r in range(s)]

    F = m
    exact = F <= 10
    rng = np.random.default_rng(random_state)
    cache = {}

    def v(bm):
        if bm in cache:
            return cache[bm]
        S_in = {i for i in range(m) if (bm >> i) & 1}
        val = _coalition_inefficiency_inputs_only(
            X, Y, dmu, S_in, rts=rts, solver=solver)
        cache[bm] = val
        return val

    shap = np.zeros(F)
    if exact:
        for i in range(F):
            for bm in range(1 << F):
                if (bm >> i) & 1:
                    continue
                bm_with = bm | (1 << i)
                size = bin(bm).count("1")
                weight = (math.factorial(size) * math.factorial(F - size - 1)
                          / math.factorial(F))
                shap[i] += weight * (v(bm_with) - v(bm))
    else:
        for _ in range(n_samples):
            perm = rng.permutation(F)
            bm = 0
            v_prev = v(0)
            for i in perm:
                bm_new = bm | (1 << i)
                v_new = v(bm_new)
                shap[i] += (v_new - v_prev)
                bm = bm_new
                v_prev = v_new
        shap /= n_samples

    abs_total = np.abs(shap).sum()
    df = pd.DataFrame({
        "role": ["input"] * m,
        "shap_value": shap,
        "abs_share_pct": 100.0 * np.abs(shap) / abs_total if abs_total > 0 else 0.0,
    }, index=in_names)
    df.attrs["sum_shap"] = float(shap.sum())
    df.attrs["dmu"] = int(dmu)
    df.attrs["method"] = "exact" if exact else f"sampled (n_samples={n_samples})"
    df.attrs["note"] = ("Attribution is for the input side; theta = 1 - sum.")
    return df.sort_values("shap_value", ascending=False)


__all__ = ["shap_efficiency"]
