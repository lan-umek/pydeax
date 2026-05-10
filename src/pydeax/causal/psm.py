"""Propensity score matching for DEA group comparisons."""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd


def psm_match(treated, X_covariates, *, k_neighbors: int = 1,
              caliper: Optional[float] = None,
              dmu_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Estimate propensity scores via logistic regression and return a
    nearest-neighbour matched cohort (1:k matching with replacement).

    Returns a DataFrame indexed by DMU with columns
    ``[treated, propensity, matched_to (list), distance]``.
    """
    import statsmodels.api as sm
    from scipy.spatial import cKDTree

    t = np.asarray(treated, int)
    if isinstance(X_covariates, pd.DataFrame):
        cov_names = list(X_covariates.columns)
        X = X_covariates.to_numpy(float)
    else:
        X = np.asarray(X_covariates, float)
        if X.ndim == 1: X = X.reshape(-1, 1)
        cov_names = [f"x{i+1}" for i in range(X.shape[1])]
    n = len(t)
    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]

    # propensity scores
    Xc = sm.add_constant(X)
    # Robust logit
    fit = None
    for method in ("newton", "bfgs", "lbfgs"):
        try:
            fit = sm.Logit(t, Xc).fit(method=method, disp=0, maxiter=200)
            break
        except Exception:
            continue
    if fit is None:
        fit = sm.Logit(t, Xc).fit_regularized(alpha=1.0, disp=0)
    ps = np.asarray(fit.predict(Xc))

    treated_idx = np.where(t == 1)[0]
    control_idx = np.where(t == 0)[0]
    if len(control_idx) == 0 or len(treated_idx) == 0:
        raise ValueError("Need at least one treated and one control observation.")

    tree = cKDTree(ps[control_idx].reshape(-1, 1))
    matches = []
    distances = []
    for i in treated_idx:
        d, idxs = tree.query(ps[i].reshape(1, -1), k=min(k_neighbors, len(control_idx)))
        d = np.atleast_1d(d).ravel()
        idxs = np.atleast_1d(idxs).ravel()
        if caliper is not None:
            keep = d <= caliper
            d = d[keep]; idxs = idxs[keep]
        matches.append([names[control_idx[j]] for j in idxs])
        distances.append(d.tolist())

    rows = []
    for k_, i in enumerate(treated_idx):
        rows.append({
            "DMU": names[i],
            "treated": 1,
            "propensity": float(ps[i]),
            "matched_to": matches[k_],
            "distances": distances[k_],
        })
    for j in control_idx:
        rows.append({
            "DMU": names[j],
            "treated": 0,
            "propensity": float(ps[j]),
            "matched_to": [],
            "distances": [],
        })
    df = pd.DataFrame(rows).set_index("DMU")
    df.attrs["covariates"] = cov_names
    df.attrs["k_neighbors"] = k_neighbors
    df.attrs["caliper"] = caliper
    df.attrs["pseudo_r2"] = float(getattr(fit, "prsquared", np.nan))
    return df


__all__ = ["psm_match"]
