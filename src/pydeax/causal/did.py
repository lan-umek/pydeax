"""Difference-in-differences for DEA efficiency."""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd


def did_efficiency(efficiency_pre, efficiency_post, treated, *,
                    dmu_names: Optional[Sequence[str]] = None,
                    cluster_robust: bool = False) -> dict:
    """Estimate the average treatment effect on the treated (ATT) using
    a 2x2 difference-in-differences on efficiency.

    Parameters
    ----------
    efficiency_pre / efficiency_post : array-like (n,)
        Efficiency of each DMU pre and post.
    treated : array-like of {0, 1}
        Treatment indicator (1 = treated, 0 = control).

    Returns
    -------
    dict with::

        {att, se, t_stat, p_value, n_treated, n_control,
         pre_mean_treated, post_mean_treated, pre_mean_control, post_mean_control,
         table}
    """
    import statsmodels.api as sm

    e0 = np.asarray(efficiency_pre, float)
    e1 = np.asarray(efficiency_post, float)
    t = np.asarray(treated, int)
    n = len(e0)
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]

    # build long DataFrame
    long = pd.DataFrame({
        "dmu": names + names,
        "efficiency": np.r_[e0, e1],
        "post": [0] * n + [1] * n,
        "treated": np.r_[t, t],
    })
    long["did"] = long["post"] * long["treated"]
    X = sm.add_constant(long[["post", "treated", "did"]].astype(float))
    y = long["efficiency"].astype(float)

    if cluster_robust:
        fit = sm.OLS(y, X).fit(cov_type="cluster",
                                 cov_kwds={"groups": long["dmu"]})
    else:
        fit = sm.OLS(y, X).fit()

    att = float(fit.params["did"])
    se = float(fit.bse["did"])
    t_stat = float(fit.tvalues["did"])
    p = float(fit.pvalues["did"])

    pre_t = float(np.nanmean(e0[t == 1])) if (t == 1).any() else np.nan
    post_t = float(np.nanmean(e1[t == 1])) if (t == 1).any() else np.nan
    pre_c = float(np.nanmean(e0[t == 0])) if (t == 0).any() else np.nan
    post_c = float(np.nanmean(e1[t == 0])) if (t == 0).any() else np.nan

    table = pd.DataFrame({
        "pre":  [pre_t, pre_c, pre_t - pre_c],
        "post": [post_t, post_c, post_t - post_c],
    }, index=["treated", "control", "diff (T-C)"])
    table["change (post-pre)"] = table["post"] - table["pre"]

    return {
        "att": att,
        "se": se,
        "t_stat": t_stat,
        "p_value": p,
        "n_treated": int((t == 1).sum()),
        "n_control": int((t == 0).sum()),
        "pre_mean_treated":  pre_t,
        "post_mean_treated": post_t,
        "pre_mean_control":  pre_c,
        "post_mean_control": post_c,
        "table": table,
        "ols_summary": fit.summary().as_text(),
    }


__all__ = ["did_efficiency"]
