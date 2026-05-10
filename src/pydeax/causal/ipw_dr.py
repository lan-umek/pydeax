"""Inverse-Probability Weighting and Doubly Robust treatment effect on DEA.

Given:
  * a binary treatment indicator (e.g. privatised = 1)
  * efficiency outcome
  * confounding covariates X
estimate the average treatment effect (ATE) of the treatment on
efficiency, robust to either propensity-score or outcome-model
misspecification.
"""
from __future__ import annotations
from typing import Dict, Any
import numpy as np


def ipw_efficiency(efficiency, treated, covariates, *,
                     model: str = "logistic", clip: float = 0.05
                     ) -> Dict[str, Any]:
    """Inverse-probability-weighted ATE estimator.

    Parameters
    ----------
    efficiency : array-like, length n
    treated : array-like of {0, 1}, length n
    covariates : 2-D array (n x p)
    model : {'logistic'}
        Currently only sklearn LogisticRegression for the propensity
        score.
    clip : float in (0, 0.5)
        Clip propensity scores to [clip, 1-clip] for numerical
        stability (Crump et al. 2009 trimming).
    """
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as e:
        raise ImportError("ipw_efficiency requires scikit-learn") from e
    Y = np.asarray(efficiency, float)
    T = np.asarray(treated, int)
    X = np.asarray(covariates, float)
    if X.ndim == 1: X = X.reshape(-1, 1)
    pscore = LogisticRegression(max_iter=200).fit(X, T).predict_proba(X)[:, 1]
    pscore = np.clip(pscore, clip, 1 - clip)
    # IPW ATE
    n = len(Y)
    weights_t = T / pscore
    weights_c = (1 - T) / (1 - pscore)
    ate = float((weights_t * Y).sum() / max(weights_t.sum(), 1e-12)
                  - (weights_c * Y).sum() / max(weights_c.sum(), 1e-12))
    # Standard error via influence function
    mu1 = (weights_t * Y).sum() / max(weights_t.sum(), 1e-12)
    mu0 = (weights_c * Y).sum() / max(weights_c.sum(), 1e-12)
    inf_fn = (T * Y / pscore - (1 - T) * Y / (1 - pscore)
                - (T - pscore) * (mu1 / pscore + mu0 / (1 - pscore)))
    se = float(inf_fn.std(ddof=1) / np.sqrt(n))
    return {
        "method":         "IPW (logistic propensity)",
        "ATE":            ate,
        "SE":             se,
        "ci95":           (ate - 1.96 * se, ate + 1.96 * se),
        "n_treated":      int(T.sum()),
        "n_control":      int((1 - T).sum()),
        "propensity":     pscore,
    }


def doubly_robust_efficiency(efficiency, treated, covariates,
                                outcome_model: str = "linear", *,
                                clip: float = 0.05) -> Dict[str, Any]:
    """Doubly robust (AIPW) ATE estimator: combines IPW with an
    outcome regression. Consistent if EITHER the propensity or the
    outcome model is correctly specified.
    """
    try:
        from sklearn.linear_model import LogisticRegression, LinearRegression
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as e:
        raise ImportError("doubly_robust_efficiency requires scikit-learn") from e
    Y = np.asarray(efficiency, float)
    T = np.asarray(treated, int)
    X = np.asarray(covariates, float)
    if X.ndim == 1: X = X.reshape(-1, 1)

    # 1. Propensity
    pscore = LogisticRegression(max_iter=200).fit(X, T).predict_proba(X)[:, 1]
    pscore = np.clip(pscore, clip, 1 - clip)

    # 2. Outcome models (separate for treated and control)
    Reg = (LinearRegression if outcome_model == "linear"
            else RandomForestRegressor)
    if T.sum() < 3 or (1 - T).sum() < 3:
        raise ValueError("Need >= 3 observations in each group.")
    m1 = Reg().fit(X[T == 1], Y[T == 1])
    m0 = Reg().fit(X[T == 0], Y[T == 0])
    mu1_hat = m1.predict(X)
    mu0_hat = m0.predict(X)

    # 3. AIPW formula
    psi = ((T * (Y - mu1_hat) / pscore + mu1_hat)
           - ((1 - T) * (Y - mu0_hat) / (1 - pscore) + mu0_hat))
    ate = float(psi.mean())
    se = float(psi.std(ddof=1) / np.sqrt(len(Y)))
    return {
        "method":         f"Doubly robust (AIPW, {outcome_model})",
        "ATE":            ate,
        "SE":             se,
        "ci95":           (ate - 1.96 * se, ate + 1.96 * se),
        "n_treated":      int(T.sum()),
        "n_control":      int((1 - T).sum()),
        "propensity":     pscore,
    }


__all__ = ["ipw_efficiency", "doubly_robust_efficiency"]
