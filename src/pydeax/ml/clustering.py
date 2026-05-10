"""Cluster DMUs by their inefficiency PATTERN (not by raw values)."""
from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd


def efficiency_clustering(result, *, k: int = 3, random_state: Optional[int] = None,
                           use_slacks: bool = True) -> pd.DataFrame:
    """KMeans cluster DMUs based on their slack pattern (or lambda profile
    if slacks are not available).  Returns a DataFrame with cluster id
    and the cluster centroid signature."""
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:
        raise ImportError("Install scikit-learn") from e

    if use_slacks and result.slacks_input is not None and result.slacks_output is not None:
        # normalise slacks by the DMU's own values
        # to avoid scale issues, we use per-DMU relative slacks
        sm = np.asarray(result.slacks_input, float)
        sp = np.asarray(result.slacks_output, float)
        # relative
        x_safe = np.where(np.asarray(result.targets_input + sm, float) == 0,
                          1, result.targets_input + sm)
        y_safe = np.where(np.asarray(result.targets_output - sp, float) == 0,
                          1, result.targets_output - sp)
        feats = np.hstack([sm / x_safe, sp / y_safe])
    elif result.lambdas is not None:
        feats = np.asarray(result.lambdas, float)
    else:
        feats = np.asarray(result.efficiency, float).reshape(-1, 1)

    feats = StandardScaler().fit_transform(feats)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    cluster = km.fit_predict(feats)
    names = result.dmu_names or [f"DMU{i+1}" for i in range(len(cluster))]
    eff = np.asarray(result.efficiency, float)

    df = pd.DataFrame({
        "DMU": names,
        "efficiency": eff,
        "cluster": cluster,
    }).set_index("DMU")
    # Cluster summary
    summary = df.groupby("cluster")["efficiency"].agg(["count", "mean", "min", "max"])
    df.attrs["cluster_summary"] = summary
    df.attrs["k"] = k
    df.attrs["inertia"] = float(km.inertia_)
    return df


__all__ = ["efficiency_clustering"]
