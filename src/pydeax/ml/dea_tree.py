"""Regression tree on efficiency vs contextual variables."""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd


def dea_tree(efficiency, X, *, max_depth: int = 4,
             min_samples_leaf: int = 2,
             random_state: Optional[int] = None,
             use_random_forest: bool = False, n_estimators: int = 200,
             feature_names: Optional[Sequence[str]] = None) -> dict:
    """Fit a regression tree (or random forest) on efficiency.

    Returns a dict with::

        {model, feature_importance, depth, leaves, predictions, r2,
         decision_rules (list of human-readable strings), feature_names}
    """
    try:
        from sklearn.tree import DecisionTreeRegressor, export_text
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as e:
        raise ImportError("Install scikit-learn: `pip install scikit-learn`") from e

    if isinstance(X, pd.DataFrame):
        feature_names = list(X.columns) if feature_names is None else list(feature_names)
        Xn = X.to_numpy(float)
    else:
        Xn = np.asarray(X, float)
        if Xn.ndim == 1: Xn = Xn.reshape(-1, 1)
        feature_names = (list(feature_names) if feature_names is not None
                         else [f"x{i+1}" for i in range(Xn.shape[1])])
    y = np.asarray(efficiency, float)
    mask = np.isfinite(y) & np.all(np.isfinite(Xn), axis=1)
    Xn = Xn[mask]; y = y[mask]

    if use_random_forest:
        model = RandomForestRegressor(n_estimators=n_estimators,
                                       max_depth=max_depth,
                                       min_samples_leaf=min_samples_leaf,
                                       random_state=random_state)
        model.fit(Xn, y)
        rules = ["(random forest -- inspect individual trees with model.estimators_[i])"]
        depth = max_depth; leaves = None
    else:
        model = DecisionTreeRegressor(max_depth=max_depth,
                                        min_samples_leaf=min_samples_leaf,
                                        random_state=random_state)
        model.fit(Xn, y)
        try:
            rules_text = export_text(model, feature_names=feature_names)
            rules = [line for line in rules_text.split("\n") if line.strip()]
        except Exception:
            rules = []
        depth = int(model.get_depth())
        leaves = int(model.get_n_leaves())

    importance = pd.Series(model.feature_importances_, index=feature_names) \
                    .sort_values(ascending=False)
    pred = model.predict(Xn)
    r2 = float(model.score(Xn, y))
    return {
        "model": model,
        "feature_importance": importance,
        "depth": depth,
        "leaves": leaves,
        "predictions": pred,
        "r2": r2,
        "decision_rules": rules,
        "feature_names": feature_names,
        "model_type": "RandomForest" if use_random_forest else "DecisionTree",
    }


__all__ = ["dea_tree"]
