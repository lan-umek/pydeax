"""Hypothesis tests for DEA.

Two families:

1. **Returns-to-scale (RTS) tests** - is the technology CRS or VRS?
   * :func:`banker_rts_test` - analytic F-test (Banker 1996)
   * :func:`simar_wilson_rts_test` - bootstrap test (Simar & Wilson 2002)

2. **Group / technology equivalence tests** - do two groups of DMUs
   operate on the same frontier?
   * :func:`banker_group_test` - F-test analogue for two groups.
   * :func:`ks_efficiency_test` - Kolmogorov-Smirnov on efficiency CDFs.
   * :func:`mannwhitney_efficiency_test` - rank-based test.
   * :func:`li_density_test` - Li (1996) bootstrap density-equality test.

References
----------
Banker (1996), Simar & Wilson (2002), Simar & Zelenyuk (2006), Li (1996).
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any
import numpy as np

from ..models.radial import ccr, bcc


# ---------------------------------------------------------------------------
# Banker (1996) F-test for CRS vs VRS
# ---------------------------------------------------------------------------
def banker_rts_test(inputs, outputs, *,
                      distribution: str = "exponential",
                      orientation: str = "input") -> Dict[str, Any]:
    """Banker (1996) F-test for CRS (H0) vs VRS (H1)."""
    from scipy import stats as _ss
    crs = ccr(inputs, outputs, orientation=orientation).efficiency
    vrs = bcc(inputs, outputs, orientation=orientation).efficiency
    if orientation == "input":
        u_crs = np.clip(1.0 - crs, 0.0, None)
        u_vrs = np.clip(1.0 - vrs, 0.0, None)
    else:
        u_crs = np.clip(crs - 1.0, 0.0, None)
        u_vrs = np.clip(vrs - 1.0, 0.0, None)

    n = len(crs)
    eps = 1e-12
    if distribution == "exponential":
        T = float(u_crs.sum() + eps) / float(u_vrs.sum() + eps)
        df = (2 * n, 2 * n)
    elif distribution == "half-normal":
        T = float((u_crs ** 2).sum() + eps) / float((u_vrs ** 2).sum() + eps)
        df = (n, n)
    else:
        raise ValueError("distribution must be 'exponential' or 'half-normal'.")

    p = float(_ss.f.sf(T, df[0], df[1]))
    return {
        "test":            f"Banker (1996) RTS F-test ({distribution})",
        "H0":              "CRS",
        "H1":              "VRS",
        "statistic":       T,
        "df_num":          df[0],
        "df_den":          df[1],
        "p_value":         p,
        "reject_at_5pct":  p < 0.05,
        "mean_eff_crs":    float(crs.mean()),
        "mean_eff_vrs":    float(vrs.mean()),
        "n":               n,
    }


# ---------------------------------------------------------------------------
# Simar-Wilson (2002) bootstrap RTS test (simplified naive resampling)
# ---------------------------------------------------------------------------
def simar_wilson_rts_test(inputs, outputs, *,
                            B: int = 200,
                            random_state: int = 0,
                            orientation: str = "input"
                            ) -> Dict[str, Any]:
    """Simar & Wilson (2002) bootstrap RTS test (naive resampling variant)."""
    inputs = np.asarray(inputs, float)
    outputs = np.asarray(outputs, float)
    if inputs.ndim == 1: inputs = inputs.reshape(-1, 1)
    if outputs.ndim == 1: outputs = outputs.reshape(-1, 1)
    n = inputs.shape[0]
    rng = np.random.default_rng(random_state)

    crs_obs = ccr(inputs, outputs, orientation=orientation).efficiency
    vrs_obs = bcc(inputs, outputs, orientation=orientation).efficiency
    s_obs = float(np.mean(crs_obs / np.maximum(vrs_obs, 1e-12)))

    s_boot = np.full(B, np.nan)
    for b in range(B):
        idx = rng.choice(n, size=n, replace=True)
        Xb = inputs[idx]; Yb = outputs[idx]
        try:
            crs_b = ccr(Xb, Yb, orientation=orientation).efficiency
            vrs_b = bcc(Xb, Yb, orientation=orientation).efficiency
            s_boot[b] = float(np.mean(crs_b / np.maximum(vrs_b, 1e-12)))
        except Exception:
            pass

    finite = s_boot[np.isfinite(s_boot)]
    if orientation == "input":
        p = float((finite <= s_obs).mean()) if len(finite) else np.nan
    else:
        p = float((finite >= s_obs).mean()) if len(finite) else np.nan
    return {
        "test":             "Simar-Wilson 2002 bootstrap RTS test",
        "H0":               "CRS",
        "H1":               "VRS",
        "statistic":        s_obs,
        "p_value":          p,
        "reject_at_5pct":   p < 0.05,
        "n_bootstrap":      B,
        "n_finite":         int(len(finite)),
        "bootstrap_mean":   float(finite.mean()) if len(finite) else np.nan,
        "bootstrap_std":    float(finite.std(ddof=1)) if len(finite) > 1 else np.nan,
    }


# ---------------------------------------------------------------------------
# Group tests
# ---------------------------------------------------------------------------
def _split_groups(values, groups):
    arr = np.asarray(values, float)
    g = np.asarray(groups)
    levels = sorted(set(g.tolist()))
    if len(levels) != 2:
        raise ValueError(f"Need exactly 2 groups; got {len(levels)}: {levels}.")
    a = arr[g == levels[0]]
    b = arr[g == levels[1]]
    return a, b, levels


def banker_group_test(inputs, outputs, groups, *,
                        model: str = "bcc",
                        distribution: str = "exponential",
                        orientation: str = "input") -> Dict[str, Any]:
    """Banker-style F-test that two groups share the same DEA frontier."""
    from scipy import stats as _ss
    inputs = np.asarray(inputs, float)
    outputs = np.asarray(outputs, float)
    groups = np.asarray(groups)
    if inputs.ndim == 1: inputs = inputs.reshape(-1, 1)
    if outputs.ndim == 1: outputs = outputs.reshape(-1, 1)

    levels = sorted(set(groups.tolist()))
    if len(levels) != 2:
        raise ValueError(f"Need exactly 2 groups; got {len(levels)}.")

    fn = bcc if model == "bcc" else ccr
    pool_eff = fn(inputs, outputs, orientation=orientation).efficiency

    results = {}
    for lev in levels:
        mask = (groups == lev)
        own_eff = fn(inputs[mask], outputs[mask],
                       orientation=orientation).efficiency
        pool_eff_g = pool_eff[mask]
        if orientation == "input":
            u_pool = np.clip(1.0 - pool_eff_g, 0.0, None)
            u_own  = np.clip(1.0 - own_eff,    0.0, None)
        else:
            u_pool = np.clip(pool_eff_g - 1.0, 0.0, None)
            u_own  = np.clip(own_eff    - 1.0, 0.0, None)

        n = int(mask.sum())
        eps = 1e-12
        if distribution == "exponential":
            T = float((u_pool.sum() + eps) / (u_own.sum() + eps))
            df1 = df2 = 2 * n
        else:
            T = float(((u_pool ** 2).sum() + eps) /
                      ((u_own ** 2).sum() + eps))
            df1 = df2 = n
        p = float(_ss.f.sf(T, df1, df2))
        results[str(lev)] = {
            "n":              n,
            "statistic":      T,
            "df":             (df1, df2),
            "p_value":        p,
            "reject_at_5pct": p < 0.05,
            "mean_pool_eff":  float(pool_eff_g.mean()),
            "mean_own_eff":   float(own_eff.mean()),
        }
    any_reject = any(v["reject_at_5pct"] for v in results.values())
    return {
        "test":            f"Banker group F-test ({distribution})",
        "H0":              "groups share the same DEA frontier",
        "H1":              "frontiers differ",
        "groups":          results,
        "reject_at_5pct":  any_reject,
    }


def ks_efficiency_test(inputs, outputs, groups, *,
                         model: str = "bcc",
                         orientation: str = "input") -> Dict[str, Any]:
    """Two-sample K-S test on group efficiency distributions
    (each estimated against the pooled frontier)."""
    from scipy import stats as _ss
    fn = bcc if model == "bcc" else ccr
    eff = fn(inputs, outputs, orientation=orientation).efficiency
    a, b, levels = _split_groups(eff, groups)
    stat, p = _ss.ks_2samp(a, b)
    return {
        "test":           "Kolmogorov-Smirnov 2-sample (efficiency)",
        "groups":         levels,
        "n":              {str(levels[0]): int(len(a)), str(levels[1]): int(len(b))},
        "mean_eff":       {str(levels[0]): float(a.mean()), str(levels[1]): float(b.mean())},
        "statistic":      float(stat),
        "p_value":        float(p),
        "reject_at_5pct": float(p) < 0.05,
    }


def mannwhitney_efficiency_test(inputs, outputs, groups, *,
                                  model: str = "bcc",
                                  orientation: str = "input"
                                  ) -> Dict[str, Any]:
    """Mann-Whitney U test on group efficiency distributions."""
    from scipy import stats as _ss
    fn = bcc if model == "bcc" else ccr
    eff = fn(inputs, outputs, orientation=orientation).efficiency
    a, b, levels = _split_groups(eff, groups)
    stat, p = _ss.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "test":           "Mann-Whitney U (efficiency)",
        "groups":         levels,
        "n":              {str(levels[0]): int(len(a)), str(levels[1]): int(len(b))},
        "mean_eff":       {str(levels[0]): float(a.mean()), str(levels[1]): float(b.mean())},
        "statistic":      float(stat),
        "p_value":        float(p),
        "reject_at_5pct": float(p) < 0.05,
    }


def li_density_test(eff_g1, eff_g2, *,
                      B: int = 500,
                      random_state: int = 0,
                      bandwidth: Optional[float] = None
                      ) -> Dict[str, Any]:
    """Li (1996) nonparametric test of equality of two densities.

    Test statistic I = integral [f_1(x) - f_2(x)]^2 dx, computed via
    Gaussian KDE. P-value via permutation bootstrap.
    """
    from scipy.stats import norm
    a = np.asarray(eff_g1, float)
    b = np.asarray(eff_g2, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        raise ValueError("Need at least 3 observations per group.")

    pooled = np.concatenate([a, b])
    if bandwidth is None:
        sd = float(pooled.std(ddof=1))
        bandwidth = 1.06 * sd * (len(pooled) ** (-0.2))

    s = np.sqrt(2.0) * bandwidth
    def _gk(d):
        return norm.pdf(d / s) / s

    def _li_stat(x1, x2):
        m1 = len(x1); m2 = len(x2)
        d11 = x1[:, None] - x1[None, :]
        d22 = x2[:, None] - x2[None, :]
        d12 = x1[:, None] - x2[None, :]
        return float(_gk(d11).sum() / (m1 ** 2)
                     + _gk(d22).sum() / (m2 ** 2)
                     - 2 * _gk(d12).sum() / (m1 * m2))

    I_obs = _li_stat(a, b)
    rng = np.random.default_rng(random_state)
    I_perm = np.empty(B)
    for k in range(B):
        perm = rng.permutation(pooled)
        I_perm[k] = _li_stat(perm[:n1], perm[n1:])

    p = float((I_perm >= I_obs).mean())
    return {
        "test":           "Li (1996) density-equality test",
        "statistic":      I_obs,
        "p_value":        p,
        "reject_at_5pct": p < 0.05,
        "n":              {"g1": n1, "g2": n2},
        "n_permutations": B,
        "bandwidth":      float(bandwidth),
    }


__all__ = ["banker_rts_test", "simar_wilson_rts_test",
           "banker_group_test", "ks_efficiency_test",
           "mannwhitney_efficiency_test", "li_density_test"]
