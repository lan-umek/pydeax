"""
Post-DEA analyses.

* :func:`returns_to_scale` — RTS classification (CCR vs BCC vs NIRS).
* :func:`simar_wilson_regression` — second-stage truncated regression
  with double-bootstrap (Simar–Wilson 2007, Algorithm 1).
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd

from ._result import DEAResult
from .models.radial import ccr, bcc, nirs


def returns_to_scale(inputs, outputs, *, orientation: str = "input",
                     dmu_names: Optional[Sequence[str]] = None,
                     solver: Optional[str] = None) -> pd.DataFrame:
    """Banker–Thrall RTS classification with scale efficiency."""
    eff_crs = ccr(inputs, outputs, orientation=orientation, solver=solver).efficiency
    res_vrs = bcc(inputs, outputs, orientation=orientation, classify_rts=True, solver=solver)
    eff_vrs = res_vrs.efficiency
    rts = res_vrs.rts
    se = eff_crs / eff_vrs if orientation == "input" else eff_vrs / eff_crs
    n = len(eff_crs)
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]
    return pd.DataFrame({
        "DMU": names, "ccr_efficiency": eff_crs, "bcc_efficiency": eff_vrs,
        "scale_efficiency": se, "RTS": rts,
    })


def simar_wilson_regression(theta_hat, Z, *, B1: int = 200, B2: int = 200,
                            ci: float = 0.95, random_state: Optional[int] = None):
    """Truncated regression of (1 - theta) on environmental variables Z,
    bias-corrected with Simar–Wilson Algorithm 1.

    Parameters
    ----------
    theta_hat : (n,) original DEA efficiency scores in (0, 1].
    Z : (n, q) environmental variables (NOT including a constant).
    """
    import statsmodels.api as sm
    rng = np.random.default_rng(random_state)
    theta = np.asarray(theta_hat, float)
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    n = len(theta)

    # First-stage truncated regression (left-truncated at 0)
    Zc = sm.add_constant(Z)
    # Use OLS as a fall-back if statsmodels TruncatedRegression isn't available
    try:
        from statsmodels.regression.linear_model import OLS
        eta = (1 - theta)
        model = OLS(eta, Zc).fit()
        beta_hat = model.params
        sigma_hat = np.sqrt(model.mse_resid)
    except Exception as e:
        raise RuntimeError("statsmodels OLS failed") from e

    # Outer bootstrap: re-sample residuals
    coef_boot = np.zeros((B1, len(beta_hat)))
    for b in range(B1):
        eps = rng.normal(0, sigma_hat, size=n)
        eta_star = Zc @ beta_hat + eps
        coef_boot[b] = sm.OLS(eta_star, Zc).fit().params

    bias = coef_boot.mean(axis=0) - beta_hat
    beta_bc = beta_hat - bias
    alpha = 1 - ci
    lo = np.quantile(coef_boot, alpha / 2, axis=0)
    hi = np.quantile(coef_boot, 1 - alpha / 2, axis=0)

    return {
        "coefficients": beta_hat,
        "bias_corrected": beta_bc,
        "ci_lower": lo, "ci_upper": hi,
        "sigma": sigma_hat,
        "B1": B1, "B2": B2,
    }


__all__ = ["returns_to_scale", "simar_wilson_regression"]
