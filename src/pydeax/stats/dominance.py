"""Stochastic-dominance tests for efficiency distributions.

Used to compare two groups of DMUs: does one group's efficiency
distribution dominate the other in a meaningful sense?

* First-order stochastic dominance (FSD): F_X(t) <= F_Y(t) for all t
  with strict inequality somewhere. X dominates Y - X gives at least
  as high efficiency at every threshold.
* Second-order (SSD): integral_{-inf}^{t} F_X(u) du <= integral F_Y(u) du
  for all t. Weaker condition, useful when FSD fails.
"""
from __future__ import annotations
from typing import Dict, Any
import numpy as np


def first_order_dominance(eff1, eff2, *,
                            B: int = 500, random_state: int = 0
                            ) -> Dict[str, Any]:
    """Test whether the distribution of ``eff1`` first-order
    stochastically dominates ``eff2`` (i.e. at every quantile,
    eff1 >= eff2).

    Test statistic: D = sup_t (F2(t) - F1(t))  (Kolmogorov-Smirnov-like).
    Positive D = eff1 dominates. P-value via permutation.
    """
    a = np.asarray(eff1, float)
    b = np.asarray(eff2, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        raise ValueError("Need at least 3 observations per group.")
    pooled = np.sort(np.concatenate([a, b]))
    F1 = np.searchsorted(np.sort(a), pooled, side="right") / n1
    F2 = np.searchsorted(np.sort(b), pooled, side="right") / n2
    D_obs = float(np.max(F2 - F1))   # positive if eff1 dominates eff2

    rng = np.random.default_rng(random_state)
    pool_all = np.concatenate([a, b])
    D_perm = np.empty(B)
    for k in range(B):
        perm = rng.permutation(pool_all)
        a_p = perm[:n1]; b_p = perm[n1:]
        pooled_p = np.sort(perm)
        F1p = np.searchsorted(np.sort(a_p), pooled_p, side="right") / n1
        F2p = np.searchsorted(np.sort(b_p), pooled_p, side="right") / n2
        D_perm[k] = float(np.max(F2p - F1p))
    p_value = float((D_perm >= D_obs).mean())
    return {
        "test":            "First-order stochastic dominance",
        "H0":              "no dominance (equal distributions)",
        "H1":              "eff1 first-order dominates eff2",
        "statistic":       D_obs,
        "p_value":         p_value,
        "reject_at_5pct":  p_value < 0.05,
        "n":               {"eff1": n1, "eff2": n2},
        "n_permutations":  B,
    }


def second_order_dominance(eff1, eff2, *,
                              B: int = 500, random_state: int = 0
                              ) -> Dict[str, Any]:
    """Second-order stochastic dominance test.

    Statistic: max integral [F2(u) - F1(u)] du from min to t, taken
    over t. Approximated by trapezoidal integration on the pooled grid.
    """
    a = np.asarray(eff1, float); b = np.asarray(eff2, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        raise ValueError("Need at least 3 observations per group.")

    def _ssd_stat(x1, x2):
        n_a, n_b = len(x1), len(x2)
        grid = np.sort(np.concatenate([x1, x2]))
        F1 = np.searchsorted(np.sort(x1), grid, side="right") / n_a
        F2 = np.searchsorted(np.sort(x2), grid, side="right") / n_b
        diff = F2 - F1
        # Cumulative integral of diff: trapezoidal at grid points
        dx = np.diff(grid, prepend=grid[0])
        cum = np.cumsum(diff * dx)
        return float(np.max(cum))

    D_obs = _ssd_stat(a, b)
    pool_all = np.concatenate([a, b])
    rng = np.random.default_rng(random_state)
    D_perm = np.empty(B)
    for k in range(B):
        perm = rng.permutation(pool_all)
        D_perm[k] = _ssd_stat(perm[:n1], perm[n1:])
    p = float((D_perm >= D_obs).mean())
    return {
        "test":            "Second-order stochastic dominance",
        "H0":              "no SSD",
        "H1":              "eff1 second-order dominates eff2",
        "statistic":       D_obs,
        "p_value":         p,
        "reject_at_5pct":  p < 0.05,
        "n":               {"eff1": n1, "eff2": n2},
        "n_permutations":  B,
    }


__all__ = ["first_order_dominance", "second_order_dominance"]
