"""Distribution-shape diagnostics for the efficiency vector."""

from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
from scipy import stats


def distribution_tests(efficiency, *, group: Optional[np.ndarray] = None
                        ) -> dict:
    """Several useful tests on the efficiency distribution.

    * Shapiro-Wilk for normality (if n <= 5000)
    * Anderson-Darling for normality
    * KS test against a uniform on [0, 1]
    * Mass at 1 (proportion of efficient DMUs)
    * Skewness, kurtosis, IQR

    If ``group`` is given (binary or categorical labels), additionally
    runs a 2-sample KS test between groups (or pairwise).

    Returns a dict.
    """
    eff = np.asarray(efficiency, float)
    eff = eff[np.isfinite(eff)]
    out = {
        "n": int(len(eff)),
        "mean": float(eff.mean()),
        "median": float(np.median(eff)),
        "sd": float(eff.std(ddof=1)) if len(eff) > 1 else np.nan,
        "min": float(eff.min()),
        "max": float(eff.max()),
        "q25": float(np.percentile(eff, 25)),
        "q75": float(np.percentile(eff, 75)),
        "iqr": float(np.percentile(eff, 75) - np.percentile(eff, 25)),
        "skewness": float(stats.skew(eff)),
        "kurtosis_excess": float(stats.kurtosis(eff)),
        "mass_at_1": float(np.mean(np.abs(eff - 1.0) < 1e-6)),
    }

    # normality
    try:
        if 3 <= len(eff) <= 5000:
            sw_stat, sw_p = stats.shapiro(eff)
            out["shapiro_stat"] = float(sw_stat)
            out["shapiro_pvalue"] = float(sw_p)
        else:
            out["shapiro_stat"] = np.nan; out["shapiro_pvalue"] = np.nan
    except Exception:
        out["shapiro_stat"] = np.nan; out["shapiro_pvalue"] = np.nan
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            ad = stats.anderson(eff, dist="norm")
        out["anderson_stat"] = float(ad.statistic)
        out["anderson_critical_5pct"] = float(ad.critical_values[2])
        out["anderson_normal_5pct"] = bool(ad.statistic < ad.critical_values[2])
    except Exception:
        out["anderson_stat"] = np.nan

    # uniform [0, 1]
    try:
        ks_stat, ks_p = stats.kstest(eff, "uniform", args=(0, 1))
        out["ks_uniform_stat"] = float(ks_stat)
        out["ks_uniform_pvalue"] = float(ks_p)
    except Exception:
        out["ks_uniform_stat"] = np.nan; out["ks_uniform_pvalue"] = np.nan

    # group comparison via KS
    if group is not None:
        g = np.asarray(group)
        levels = sorted(set(g.tolist()), key=str)
        ks_pairs = {}
        for i in range(len(levels)):
            for j in range(i + 1, len(levels)):
                a = eff[g == levels[i]]; b = eff[g == levels[j]]
                if len(a) >= 2 and len(b) >= 2:
                    s, p = stats.ks_2samp(a, b)
                    ks_pairs[f"{levels[i]} vs {levels[j]}"] = (float(s), float(p))
        out["ks_pairs"] = ks_pairs
    return out


__all__ = ["distribution_tests"]
