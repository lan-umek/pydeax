"""Anomaly detection on DEA efficiency / slacks.

Identifies DMUs whose efficiency profile is unusual relative to the
rest of the sample. Useful for fraud detection, audit selection, or
just sanity-checking a dataset before publication.

Three methods:
* ``"isolation_forest"`` - sklearn's IsolationForest (default)
* ``"local_outlier"``    - sklearn's LocalOutlierFactor
* ``"zscore"``           - simple |z| > threshold on efficiency
"""
from __future__ import annotations
from typing import Optional, Dict, Any, Sequence
import numpy as np
import pandas as pd


def detect_anomalies(efficiency, *,
                       slacks_input=None, slacks_output=None,
                       method: str = "isolation_forest",
                       contamination: float = 0.1,
                       z_threshold: float = 2.5,
                       random_state: int = 0,
                       dmu_names: Optional[Sequence[str]] = None
                       ) -> Dict[str, Any]:
    """Flag DMUs whose efficiency profile is unusual.

    Combines efficiency and (optionally) input / output slacks into
    a feature matrix; runs the chosen detector.

    Parameters
    ----------
    efficiency : array-like, length n
    slacks_input, slacks_output : array-like, optional (n x m, n x s)
    method : {'isolation_forest', 'local_outlier', 'zscore'}
    contamination : float in (0, 0.5)
        Expected fraction of anomalies (only for IF / LOF).
    z_threshold : float
        Threshold for the zscore method.
    random_state : int
        Seed for IF / LOF.
    dmu_names : sequence of str, optional

    Returns
    -------
    dict with
        ``method``         - the method used
        ``is_anomaly``     - boolean array of length n
        ``score``          - anomaly score (higher = more anomalous)
        ``flagged``        - DataFrame of flagged DMUs sorted by score
    """
    eff = np.asarray(efficiency, float).reshape(-1, 1)
    n = eff.shape[0]
    feats = [eff]
    if slacks_input is not None:
        sin = np.asarray(slacks_input, float)
        if sin.ndim == 1: sin = sin.reshape(-1, 1)
        feats.append(sin)
    if slacks_output is not None:
        sout = np.asarray(slacks_output, float)
        if sout.ndim == 1: sout = sout.reshape(-1, 1)
        feats.append(sout)
    F = np.column_stack(feats)
    # Replace NaN with column means for robustness
    col_mean = np.nanmean(F, axis=0)
    inds = np.where(np.isnan(F))
    F[inds] = np.take(col_mean, inds[1])

    if method == "isolation_forest":
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError as e:
            raise ImportError("Anomaly detection requires scikit-learn") from e
        clf = IsolationForest(contamination=contamination,
                                random_state=random_state)
        labels = clf.fit_predict(F)            # 1 = inlier, -1 = outlier
        score = -clf.score_samples(F)          # higher = more anomalous
        is_anom = labels == -1
    elif method == "local_outlier":
        try:
            from sklearn.neighbors import LocalOutlierFactor
        except ImportError as e:
            raise ImportError("Anomaly detection requires scikit-learn") from e
        clf = LocalOutlierFactor(contamination=contamination,
                                    n_neighbors=min(20, n - 1))
        labels = clf.fit_predict(F)
        score = -clf.negative_outlier_factor_
        is_anom = labels == -1
    elif method == "zscore":
        z = (eff.flatten() - eff.mean()) / max(eff.std(ddof=1), 1e-12)
        score = np.abs(z)
        is_anom = score > z_threshold
    else:
        raise ValueError(f"Unknown method {method!r}")

    names = (list(dmu_names) if dmu_names is not None
              else [f"DMU{i+1}" for i in range(n)])
    flagged = pd.DataFrame({
        "DMU":         [names[i] for i in range(n) if is_anom[i]],
        "efficiency":  [float(eff[i, 0]) for i in range(n) if is_anom[i]],
        "anomaly_score": [float(score[i]) for i in range(n) if is_anom[i]],
    }).sort_values("anomaly_score", ascending=False).reset_index(drop=True)
    return {
        "method":     method,
        "is_anomaly": is_anom,
        "score":      score,
        "flagged":    flagged,
        "n_flagged":  int(is_anom.sum()),
    }


__all__ = ["detect_anomalies"]
