"""Correlation analyses with significance testing."""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd
from scipy import stats


def _corr_pair(x, y, method="pearson"):
    """Return (coef, p-value) using scipy."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, np.nan
    x = x[mask]; y = y[mask]
    if method == "pearson":
        r, p = stats.pearsonr(x, y)
    elif method == "spearman":
        r, p = stats.spearmanr(x, y)
    elif method == "kendall":
        r, p = stats.kendalltau(x, y)
    else:
        raise ValueError(f"Unknown method: {method!r}")
    return float(r), float(p)


def correlation_matrix(df: pd.DataFrame, *, method: str = "pearson"
                        ) -> dict:
    """Pairwise correlations with p-values.

    Parameters
    ----------
    df : pandas.DataFrame
        Numeric columns are correlated; non-numeric columns are ignored.
    method : 'pearson' | 'spearman' | 'kendall'

    Returns
    -------
    dict with keys ``'corr'``, ``'pvalues'`` (both DataFrames) and
    ``'method'`` (str).
    """
    num = df.select_dtypes(include="number")
    cols = num.columns
    n = len(cols)
    R = np.full((n, n), np.nan)
    P = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                R[i, j] = 1.0; P[i, j] = 0.0
            else:
                R[i, j], P[i, j] = _corr_pair(num.iloc[:, i], num.iloc[:, j], method)
    return {
        "corr":     pd.DataFrame(R, index=cols, columns=cols),
        "pvalues":  pd.DataFrame(P, index=cols, columns=cols),
        "method":   method,
    }


def correlation_with_efficiency(efficiency, df: pd.DataFrame, *,
                                 method: str = "pearson") -> pd.DataFrame:
    """Correlation of each numeric column in *df* with the efficiency vector.

    Returns a DataFrame indexed by column name with columns
    ``[r, p_value, n, significant_5pct]``.
    """
    eff = np.asarray(efficiency, float)
    num = df.select_dtypes(include="number")
    rows = []
    for c in num.columns:
        r, p = _corr_pair(eff, num[c].to_numpy(float), method)
        n = int(np.isfinite(eff).sum() & np.isfinite(num[c]).sum())
        rows.append({"variable": c, "r": r, "p_value": p,
                     "n": n,
                     "significant_5pct": (np.isfinite(p) and p < 0.05)})
    out = pd.DataFrame(rows).set_index("variable")
    out.attrs["method"] = method
    return out


__all__ = ["correlation_matrix", "correlation_with_efficiency"]
