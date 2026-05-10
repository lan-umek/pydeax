"""
Post-DEA regressions: OLS, Tobit (censored), Logit.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd
from scipy import stats, optimize


def _design_matrix(X, names=None, add_constant=True):
    if isinstance(X, pd.DataFrame):
        names = list(X.columns) if names is None else list(names)
        X = X.to_numpy(float)
    else:
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        names = (list(names) if names is not None
                 else [f"x{i+1}" for i in range(X.shape[1])])
    if add_constant:
        X = np.column_stack([np.ones(len(X)), X])
        names = ["const"] + names
    return X, names


# ============================================================ OLS
def ols_efficiency(efficiency, X, *, names=None, add_constant: bool = True) -> dict:
    """Plain OLS regression of efficiency on X."""
    import statsmodels.api as sm
    Xd, nm = _design_matrix(X, names, add_constant=add_constant)
    y = np.asarray(efficiency, float)
    mask = np.isfinite(y) & np.all(np.isfinite(Xd), axis=1)
    Xd = Xd[mask]; y = y[mask]
    fit = sm.OLS(y, Xd).fit()
    summary_df = pd.DataFrame({
        "coef": fit.params,
        "std_err": fit.bse,
        "t": fit.tvalues,
        "p_value": fit.pvalues,
        "ci_lower": fit.conf_int()[:, 0],
        "ci_upper": fit.conf_int()[:, 1],
    }, index=nm)
    return {
        "model": "OLS",
        "summary_df": summary_df,
        "coef": fit.params, "std_err": fit.bse,
        "t": fit.tvalues, "p_value": fit.pvalues,
        "ci_lower": fit.conf_int()[:, 0],
        "ci_upper": fit.conf_int()[:, 1],
        "r_squared": float(fit.rsquared),
        "adj_r_squared": float(fit.rsquared_adj),
        "n": int(fit.nobs), "k": int(len(nm)),
        "dof_residual": int(fit.df_resid),
        "f_stat": float(fit.fvalue),
        "f_pvalue": float(fit.f_pvalue),
        "residuals": fit.resid,
        "fitted": fit.fittedvalues,
        "names": nm,
    }


# ============================================================ Tobit
def _tobit_neg_loglik(params, X, y, lower, upper):
    k = X.shape[1]
    beta = params[:k]
    log_sigma = params[k]
    sigma = np.exp(log_sigma)
    Xb = X @ beta
    z = (y - Xb) / sigma
    unc = (y > lower + 1e-12) & (y < upper - 1e-12)
    ll = 0.0
    if unc.any():
        ll += np.sum(stats.norm.logpdf(z[unc]) - np.log(sigma))
    lc = (y <= lower + 1e-12)
    if lc.any():
        ll += np.sum(stats.norm.logcdf((lower - Xb[lc]) / sigma))
    rc = (y >= upper - 1e-12)
    if rc.any():
        ll += np.sum(stats.norm.logsf((upper - Xb[rc]) / sigma))
    return -ll


def tobit_efficiency(efficiency, X, *, lower: float = 0.0, upper: float = 1.0,
                     names=None, add_constant: bool = True) -> dict:
    """Censored Tobit regression for efficiency in [lower, upper]."""
    Xd, nm = _design_matrix(X, names, add_constant=add_constant)
    y = np.asarray(efficiency, float)
    mask = np.isfinite(y) & np.all(np.isfinite(Xd), axis=1)
    Xd = Xd[mask]; y = y[mask]
    n, k = Xd.shape
    ols_beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    sigma0 = max(float((y - Xd @ ols_beta).std()), 1e-3)
    p0 = np.concatenate([ols_beta, [np.log(sigma0)]])
    res = optimize.minimize(_tobit_neg_loglik, p0, args=(Xd, y, lower, upper),
                            method="BFGS")
    beta = res.x[:k]
    sigma = float(np.exp(res.x[k]))
    ll = -res.fun
    try:
        H = optimize.approx_fprime(res.x,
                                    lambda p: optimize.approx_fprime(
                                        p, _tobit_neg_loglik, 1e-5,
                                        Xd, y, lower, upper),
                                    1e-5)
        H = np.array(H)
        cov = np.linalg.pinv(H)
        se = np.sqrt(np.clip(np.diag(cov)[:k], 0, None))
    except Exception:
        se = np.full(k, np.nan)
    z_stat = beta / se
    p_val = 2 * (1 - stats.norm.cdf(np.abs(z_stat)))
    ci_lo = beta - 1.96 * se
    ci_hi = beta + 1.96 * se
    summary_df = pd.DataFrame({
        "coef": beta, "std_err": se, "z": z_stat, "p_value": p_val,
        "ci_lower": ci_lo, "ci_upper": ci_hi,
    }, index=nm)
    return {
        "model": "Tobit",
        "summary_df": summary_df,
        "coef": beta, "std_err": se, "z": z_stat, "p_value": p_val,
        "ci_lower": ci_lo, "ci_upper": ci_hi,
        "sigma": sigma,
        "log_likelihood": float(ll),
        "n": int(n), "k": int(k),
        "lower": float(lower), "upper": float(upper),
        "names": nm,
    }


# ============================================================ Logit
def logit_efficiency(efficiency, X, *, threshold: float = 1.0, tol: float = 1e-6,
                     names=None, add_constant: bool = True) -> dict:
    """Logistic regression of (efficient = 1, inefficient = 0) on X.

    Robust to small samples and quasi-separation: tries multiple optimisers
    and falls back to L2-regularised fit if the Hessian is singular.
    """
    import statsmodels.api as sm
    eff = np.asarray(efficiency, float)
    y = (np.abs(eff - threshold) < tol).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError(
            "All DMUs are in the same class - cannot fit logit "
            f"(n_efficient={int(y.sum())}, n_inefficient={int(len(y) - y.sum())}).")
    Xd, nm = _design_matrix(X, names, add_constant=add_constant)
    mask = np.isfinite(y) & np.all(np.isfinite(Xd), axis=1)
    Xd = Xd[mask]; y = y[mask]

    fit = None
    last_err = None
    for method in ("newton", "bfgs", "lbfgs"):
        try:
            fit = sm.Logit(y, Xd).fit(method=method, disp=0, maxiter=200)
            # sanity-check that bse is finite (Hessian was good)
            if not np.all(np.isfinite(fit.bse)):
                raise np.linalg.LinAlgError("non-finite std errors")
            break
        except Exception as e:
            last_err = e
            fit = None
            continue
    if fit is None:
        # L2 ridge fallback
        try:
            fit = sm.Logit(y, Xd).fit_regularized(alpha=1.0, disp=0)
        except Exception:
            raise RuntimeError(
                "Logit failed to converge. The data may have perfect "
                f"separation. Original error: {last_err}")

    # Defensive: some fits don't have certain attributes
    def _safe(attr, default):
        v = getattr(fit, attr, default)
        return v if v is not None else default

    bse = np.asarray(_safe("bse", np.full(Xd.shape[1], np.nan)))
    tvalues = np.asarray(_safe("tvalues", np.full(Xd.shape[1], np.nan)))
    pvalues = np.asarray(_safe("pvalues", np.full(Xd.shape[1], np.nan)))
    try:
        ci = np.asarray(fit.conf_int())
        ci_lo, ci_hi = ci[:, 0], ci[:, 1]
    except Exception:
        ci_lo = fit.params - 1.96 * bse
        ci_hi = fit.params + 1.96 * bse
    try:
        prsquared = float(fit.prsquared)
    except Exception:
        prsquared = np.nan
    try:
        llf = float(fit.llf)
    except Exception:
        llf = np.nan

    summary_df = pd.DataFrame({
        "coef": np.asarray(fit.params),
        "std_err": bse,
        "z": tvalues,
        "p_value": pvalues,
        "odds_ratio": np.exp(np.asarray(fit.params)),
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
    }, index=nm)
    return {
        "model": "Logit",
        "summary_df": summary_df,
        "coef": np.asarray(fit.params), "std_err": bse,
        "z": tvalues, "p_value": pvalues,
        "odds_ratio": np.exp(np.asarray(fit.params)),
        "ci_lower": ci_lo, "ci_upper": ci_hi,
        "pseudo_r2": prsquared,
        "log_likelihood": llf,
        "n": int(len(y)), "k": int(len(nm)),
        "names": nm,
    }


__all__ = ["ols_efficiency", "tobit_efficiency", "logit_efficiency"]
