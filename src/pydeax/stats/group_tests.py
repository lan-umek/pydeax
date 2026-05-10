"""Group comparison tests with automatic test selection and effect sizes."""

from __future__ import annotations
from typing import Optional, Sequence, Dict, Any, List
import numpy as np
import pandas as pd
from scipy import stats


def _shapiro_safe(x):
    if len(x) < 3 or len(x) > 5000:
        return np.nan, np.nan
    try:
        s, p = stats.shapiro(x)
        return float(s), float(p)
    except Exception:
        return np.nan, np.nan


def _cohens_d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled_sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) +
                         (len(b) - 1) * b.var(ddof=1)) /
                        (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else np.nan


def _eta_squared(values, groups):
    """Eta-squared for one-way ANOVA."""
    df = pd.DataFrame({"v": values, "g": groups}).dropna()
    grand = df["v"].mean()
    ss_total = ((df["v"] - grand) ** 2).sum()
    ss_between = sum(len(g) * (g["v"].mean() - grand) ** 2
                     for _, g in df.groupby("g"))
    return ss_between / ss_total if ss_total > 0 else np.nan


def compare_groups(values, groups, *, test: str = "auto",
                   alpha: float = 0.05) -> Dict[str, Any]:
    """Compare two or more groups on a continuous outcome.

    Parameters
    ----------
    values : array-like
        Continuous outcome (e.g. efficiency score).
    groups : array-like
        Group labels (any hashable, same length as ``values``).
    test : {'auto', 't', 'welch', 'mannwhitney', 'anova', 'kruskal'}
        ``'auto'`` selects: t-test if two groups & both look normal &
        equal variance, Welch if two groups but unequal variance,
        Mann-Whitney if two groups but non-normal, ANOVA for >2 groups
        if all normal, Kruskal-Wallis otherwise.

    Returns a dict with::

        {test, statistic, p_value, n_per_group, mean_per_group,
         effect_size, effect_size_name, normality, equal_variance, interpretation}
    """
    df = pd.DataFrame({"v": np.asarray(values, float),
                       "g": np.asarray(groups)}).dropna()
    levels = sorted(df["g"].unique().tolist(), key=str)
    samples = [df.loc[df["g"] == lev, "v"].to_numpy() for lev in levels]
    n_per = {str(lev): int(len(s)) for lev, s in zip(levels, samples)}
    mean_per = {str(lev): float(np.mean(s)) for lev, s in zip(levels, samples)}

    # --- diagnostics -----------------------------------------------------
    normality = {str(lev): _shapiro_safe(s)[1] for lev, s in zip(levels, samples)}
    if len(samples) >= 2:
        try:
            lev_p = float(stats.levene(*samples, center="median").pvalue)
        except Exception:
            lev_p = np.nan
    else:
        lev_p = np.nan
    equal_variance = (lev_p > alpha) if np.isfinite(lev_p) else None
    all_normal = all((p is np.nan or p > alpha) for p in normality.values())

    # --- choose test if auto --------------------------------------------
    if test == "auto":
        if len(levels) < 2:
            raise ValueError("Need at least 2 groups.")
        if len(levels) == 2:
            if not all_normal:
                test = "mannwhitney"
            elif equal_variance is False:
                test = "welch"
            else:
                test = "t"
        else:
            test = "anova" if all_normal else "kruskal"

    # --- run test --------------------------------------------------------
    eff_name = ""
    eff_value = np.nan
    interp = ""
    if test == "t":
        s, p = stats.ttest_ind(*samples, equal_var=True)
        eff_value = _cohens_d(samples[0], samples[1]); eff_name = "Cohen's d"
    elif test == "welch":
        s, p = stats.ttest_ind(*samples, equal_var=False)
        eff_value = _cohens_d(samples[0], samples[1]); eff_name = "Cohen's d"
    elif test == "mannwhitney":
        s, p = stats.mannwhitneyu(samples[0], samples[1], alternative="two-sided")
        # Rank-biserial effect size
        n1, n2 = len(samples[0]), len(samples[1])
        eff_value = 1 - 2 * float(s) / (n1 * n2)
        eff_name = "rank-biserial r"
    elif test == "anova":
        s, p = stats.f_oneway(*samples)
        eff_value = _eta_squared(df["v"].to_numpy(), df["g"].to_numpy())
        eff_name = "eta-squared"
    elif test == "kruskal":
        s, p = stats.kruskal(*samples)
        eff_value = _eta_squared(df["v"].to_numpy(), df["g"].to_numpy())
        eff_name = "eta-squared"
    else:
        raise ValueError(f"Unknown test: {test!r}")

    if np.isfinite(p):
        interp = f"p = {p:.4g} {'(< α=0.05)' if p < alpha else '(>= α=0.05)'}"

    return {
        "test": test,
        "statistic": float(s),
        "p_value": float(p),
        "n_per_group": n_per,
        "mean_per_group": mean_per,
        "effect_size": eff_value,
        "effect_size_name": eff_name,
        "normality": normality,
        "equal_variance": equal_variance,
        "interpretation": interp,
    }


def compare_efficient_vs_inefficient(efficiency, df: pd.DataFrame, *,
                                      tol: float = 1e-6) -> pd.DataFrame:
    """For every numeric column in df, test whether the *means* differ
    between efficient (eff = 1) and inefficient DMUs.  Returns a tidy
    DataFrame with one row per variable."""
    eff = np.asarray(efficiency, float)
    is_eff = (np.abs(eff - 1.0) < tol).astype(int)  # 1 = efficient
    n_e = int(is_eff.sum()); n_i = int(len(is_eff) - n_e)
    if n_e == 0 or n_i == 0:
        raise ValueError("Need at least one efficient AND one inefficient DMU "
                         f"(got n_efficient={n_e}, n_inefficient={n_i}).")
    num = df.select_dtypes(include="number")
    rows = []
    for c in num.columns:
        v = num[c].to_numpy(float)
        try:
            res = compare_groups(v, is_eff)
            rows.append({
                "variable": c,
                "test": res["test"],
                "mean_efficient":   res["mean_per_group"].get("1", np.nan),
                "mean_inefficient": res["mean_per_group"].get("0", np.nan),
                "diff_eff_minus_ineff":
                    res["mean_per_group"].get("1", np.nan)
                    - res["mean_per_group"].get("0", np.nan),
                "statistic": res["statistic"],
                "p_value":   res["p_value"],
                "effect_size": res["effect_size"],
                "effect_size_name": res["effect_size_name"],
                "n_efficient":   res["n_per_group"].get("1", 0),
                "n_inefficient": res["n_per_group"].get("0", 0),
            })
        except Exception as e:
            rows.append({"variable": c, "test": "error", "p_value": np.nan,
                         "error": str(e)})
    return pd.DataFrame(rows).set_index("variable")


__all__ = ["compare_groups", "compare_efficient_vs_inefficient"]
