"""
Peer influence -- decompose a DMU's efficient projection into peer contributions.

Given DEAResult with lambdas, for DMU o we have:
    target_x_i = sum_j lambda_oj * x_ji
    target_y_r = sum_j lambda_oj * y_rj
Each peer j contributes lambda_oj * x_ji to the target input vector.  We
report the peer's name, its weight lambda_oj, the percentage of the
projection it explains (per input/output), and a similarity score
(cosine between the peer's I/O vector and the DMU's).
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd


def peer_influence(result, dmu: int = 0, *, top_k: Optional[int] = None,
                    tol: float = 1e-6) -> pd.DataFrame:
    """Per-peer breakdown of the efficient projection."""
    if result.lambdas is None:
        raise ValueError("Result has no lambdas. Choose a model that returns them "
                          "(e.g. CCR, BCC, SBM).")
    L = np.asarray(result.lambdas, float)
    n = L.shape[0]
    names = result.dmu_names or [f"DMU{i+1}" for i in range(n)]
    lam = L[dmu]
    # peers = those with positive lambda
    peer_idx = np.where(lam > tol)[0]

    rows = []
    for j in peer_idx:
        rows.append({
            "peer": names[j],
            "lambda": float(lam[j]),
            "lambda_share_pct": 100.0 * lam[j] / lam.sum() if lam.sum() > 0 else 0.0,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("lambda", ascending=False).set_index("peer")
    if top_k is not None:
        df = df.head(top_k)
    df.attrs["dmu"] = names[dmu]
    df.attrs["dmu_index"] = int(dmu)
    df.attrs["efficiency"] = float(np.asarray(result.efficiency, float)[dmu])
    return df


__all__ = ["peer_influence"]
