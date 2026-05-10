"""2-D embedding of DMUs based on their peer profile (lambda matrix)."""
from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd


def peer_embedding(result, *, method: str = "pca", n_components: int = 2,
                    random_state: Optional[int] = None) -> pd.DataFrame:
    """Embed each DMU into a low-dimensional space based on its lambda
    vector (i.e. its peer profile).

    DMUs whose efficient projection uses the same peers will be close.

    method: 'pca' (default) or 'umap' if installed.
    """
    if result.lambdas is None:
        raise ValueError("Result has no lambdas.")
    L = np.asarray(result.lambdas, float)
    names = result.dmu_names or [f"DMU{i+1}" for i in range(L.shape[0])]
    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=n_components, random_state=random_state)
            emb = reducer.fit_transform(L)
        except ImportError:
            method = "pca"
    if method == "pca":
        from sklearn.decomposition import PCA
        emb = PCA(n_components=n_components, random_state=random_state).fit_transform(L)
    cols = [f"dim{i+1}" for i in range(emb.shape[1])]
    df = pd.DataFrame(emb, index=names, columns=cols)
    df["efficiency"] = np.asarray(result.efficiency, float)
    df.attrs["method"] = method
    return df


__all__ = ["peer_embedding"]
