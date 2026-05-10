"""High-level dispatcher: pick & run a method by name."""
from __future__ import annotations
from typing import Optional, Sequence
import pandas as pd

from .core import (impute_mean, impute_median, impute_constant,
                    impute_group_mean, impute_knn, impute_iterative,
                    impute_regression, impute_drop, ImputationReport)
from .panel import (impute_panel_ffill, impute_panel_bfill,
                     impute_panel_linear, impute_panel_mean)


METHODS = [
    "drop", "mean", "median", "constant", "group_mean",
    "knn", "iterative", "regression",
    "panel_ffill", "panel_bfill", "panel_linear", "panel_mean",
]


def impute_auto(df: pd.DataFrame, method: str = "mean", *,
                 columns: Optional[Sequence[str]] = None,
                 dmu_col: Optional[str] = None,
                 time_col: Optional[str] = None,
                 group_col: Optional[str] = None,
                 target: Optional[str] = None,
                 **kwargs
                 ) -> tuple[pd.DataFrame, ImputationReport]:
    """Apply the requested imputation method by name.

    Parameters
    ----------
    method : str
        One of :data:`METHODS`.
    columns : sequence of str, optional
        Restrict imputation to these columns. If None, all numeric columns
        are imputed.
    dmu_col, time_col : str, optional
        Required for ``panel_*`` methods.
    group_col : str, optional
        Required for ``"group_mean"``.
    target : str, optional
        Required for ``"regression"``.
    **kwargs
        Forwarded to the underlying method (e.g. ``n_neighbors`` for KNN).
    """
    method = method.lower()
    if method == "drop":
        return impute_drop(df, columns=columns, **kwargs)
    if method == "mean":
        return impute_mean(df, columns=columns)
    if method == "median":
        return impute_median(df, columns=columns)
    if method == "constant":
        return impute_constant(df, columns=columns,
                                value=kwargs.get("value", 0.0))
    if method == "group_mean":
        if not group_col:
            raise ValueError("group_mean requires group_col=...")
        return impute_group_mean(df, group_col, columns=columns,
                                   fallback=kwargs.get("fallback", "global"))
    if method == "knn":
        return impute_knn(df, columns=columns,
                           n_neighbors=kwargs.get("n_neighbors", 5),
                           weights=kwargs.get("weights", "uniform"))
    if method == "iterative":
        return impute_iterative(df, columns=columns,
                                  max_iter=kwargs.get("max_iter", 10),
                                  random_state=kwargs.get("random_state", 0))
    if method == "regression":
        if not target:
            raise ValueError("regression requires target=...")
        return impute_regression(df, target,
                                   features=kwargs.get("features"),
                                   model=kwargs.get("model", "ridge"))
    if method == "panel_ffill":
        if not (dmu_col and time_col):
            raise ValueError("panel_ffill requires dmu_col= and time_col=")
        return impute_panel_ffill(df, dmu_col, time_col, columns=columns)
    if method == "panel_bfill":
        if not (dmu_col and time_col):
            raise ValueError("panel_bfill requires dmu_col= and time_col=")
        return impute_panel_bfill(df, dmu_col, time_col, columns=columns)
    if method == "panel_linear":
        if not (dmu_col and time_col):
            raise ValueError("panel_linear requires dmu_col= and time_col=")
        return impute_panel_linear(df, dmu_col, time_col, columns=columns,
                            limit_direction=kwargs.get("limit_direction", "both"))
    if method == "panel_mean":
        if not dmu_col:
            raise ValueError("panel_mean requires dmu_col=")
        return impute_panel_mean(df, dmu_col, columns=columns)

    raise ValueError(f"Unknown method {method!r}. Choose from {METHODS}.")
