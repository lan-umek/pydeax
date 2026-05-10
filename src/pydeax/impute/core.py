"""Core (cross-sectional) imputation methods + missing-value diagnostics."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Sequence, Dict, Any, List
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column summary of missing values.

    Columns: ``n_missing``, ``pct_missing``, ``dtype``, ``n_unique``.
    Rows are sorted by descending fraction missing.
    """
    n = len(df)
    rows = []
    for c in df.columns:
        s = df[c]
        nm = int(s.isna().sum())
        rows.append({
            "column":      c,
            "n_missing":   nm,
            "pct_missing": (nm / n * 100.0) if n else 0.0,
            "dtype":       str(s.dtype),
            "n_unique":    int(s.nunique(dropna=True)),
        })
    out = pd.DataFrame(rows).sort_values("pct_missing", ascending=False)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Report container
# ---------------------------------------------------------------------------
@dataclass
class ImputationReport:
    """Records what was imputed, by which method, and how many cells changed.

    Attributes
    ----------
    method : str
        Short name of the method (e.g. ``"mean"``, ``"knn"``).
    columns : list[str]
        Columns that were imputed.
    n_imputed_per_column : dict[str, int]
        How many cells were filled in each column.
    params : dict[str, Any]
        Method-specific parameters (e.g. ``{"n_neighbors": 5}``).
    fill_values : dict[str, Any], optional
        For simple methods (mean / median / constant), the value substituted.
    n_rows_dropped : int
        Rows dropped (only for :func:`impute_drop`).
    """
    method: str = ""
    columns: List[str] = field(default_factory=list)
    n_imputed_per_column: Dict[str, int] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    fill_values: Dict[str, Any] = field(default_factory=dict)
    n_rows_dropped: int = 0

    @property
    def n_imputed(self) -> int:
        """Total number of cells imputed."""
        return sum(self.n_imputed_per_column.values())

    def as_dataframe(self) -> pd.DataFrame:
        """Per-column report DataFrame."""
        rows = []
        for c in self.columns:
            rows.append({
                "column":     c,
                "method":     self.method,
                "n_imputed":  self.n_imputed_per_column.get(c, 0),
                "fill_value": self.fill_values.get(c, ""),
            })
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        n = self.n_imputed
        cols = ", ".join(self.columns) if self.columns else "(none)"
        return (f"ImputationReport(method={self.method!r}, "
                f"n_imputed={n}, columns=[{cols}])")


def _select_numeric_targets(df: pd.DataFrame,
                             columns: Optional[Sequence[str]]) -> List[str]:
    """Resolve target column list, restricting to numeric columns."""
    if columns is None:
        cols = list(df.select_dtypes(include="number").columns)
    else:
        cols = [c for c in columns if c in df.columns]
    return cols


def _record_imputed(report: ImputationReport, before: pd.DataFrame,
                     after: pd.DataFrame, cols: Sequence[str]):
    for c in cols:
        n = int(before[c].isna().sum() - after[c].isna().sum())
        report.n_imputed_per_column[c] = n


# ---------------------------------------------------------------------------
# Simple methods
# ---------------------------------------------------------------------------
def impute_mean(df: pd.DataFrame, *,
                columns: Optional[Sequence[str]] = None
                ) -> tuple[pd.DataFrame, ImputationReport]:
    """Replace NaN in numeric ``columns`` with the column mean."""
    cols = _select_numeric_targets(df, columns)
    out = df.copy()
    rep = ImputationReport(method="mean", columns=cols)
    for c in cols:
        m = float(df[c].mean(skipna=True))
        out[c] = out[c].fillna(m)
        rep.fill_values[c] = m
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_median(df: pd.DataFrame, *,
                  columns: Optional[Sequence[str]] = None
                  ) -> tuple[pd.DataFrame, ImputationReport]:
    """Replace NaN in numeric ``columns`` with the column median."""
    cols = _select_numeric_targets(df, columns)
    out = df.copy()
    rep = ImputationReport(method="median", columns=cols)
    for c in cols:
        m = float(df[c].median(skipna=True))
        out[c] = out[c].fillna(m)
        rep.fill_values[c] = m
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_constant(df: pd.DataFrame, value: float = 0.0, *,
                    columns: Optional[Sequence[str]] = None
                    ) -> tuple[pd.DataFrame, ImputationReport]:
    """Replace NaN with a single constant ``value``."""
    cols = _select_numeric_targets(df, columns)
    out = df.copy()
    rep = ImputationReport(method="constant", columns=cols,
                            params={"value": value})
    for c in cols:
        out[c] = out[c].fillna(value)
        rep.fill_values[c] = value
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_group_mean(df: pd.DataFrame, group_col: str, *,
                       columns: Optional[Sequence[str]] = None,
                       fallback: str = "global"
                       ) -> tuple[pd.DataFrame, ImputationReport]:
    """Replace NaN with the mean inside each group defined by ``group_col``.

    ``fallback`` controls what happens when the group mean is itself NaN
    (no observed values in the group): ``"global"`` (default) uses the
    column-wide mean, ``"none"`` leaves it as NaN.
    """
    if group_col not in df.columns:
        raise KeyError(f"group_col {group_col!r} not in DataFrame columns.")
    cols = [c for c in _select_numeric_targets(df, columns) if c != group_col]
    out = df.copy()
    rep = ImputationReport(method="group_mean", columns=cols,
                            params={"group_col": group_col, "fallback": fallback})
    grp = out.groupby(group_col, dropna=False)
    for c in cols:
        out[c] = grp[c].transform(lambda s: s.fillna(s.mean()))
        if fallback == "global":
            out[c] = out[c].fillna(float(df[c].mean(skipna=True)))
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_drop(df: pd.DataFrame, *,
                 columns: Optional[Sequence[str]] = None,
                 how: str = "any"
                 ) -> tuple[pd.DataFrame, ImputationReport]:
    """Drop rows containing missing values.

    ``how`` is forwarded to :meth:`pandas.DataFrame.dropna` (``"any"`` or
    ``"all"``). When ``columns`` is given, only NaNs in those columns count.
    """
    cols = list(columns) if columns else list(df.columns)
    before_n = len(df)
    out = df.dropna(subset=cols, how=how).reset_index(drop=True)
    rep = ImputationReport(method="drop", columns=cols,
                            params={"how": how},
                            n_rows_dropped=before_n - len(out))
    return out, rep


# ---------------------------------------------------------------------------
# Multivariate methods (sklearn)
# ---------------------------------------------------------------------------
def impute_knn(df: pd.DataFrame, n_neighbors: int = 5, *,
                columns: Optional[Sequence[str]] = None,
                weights: str = "uniform"
                ) -> tuple[pd.DataFrame, ImputationReport]:
    """K-nearest-neighbours imputation (uses :class:`sklearn.impute.KNNImputer`).

    Distances are computed on the *numeric* portion of the DataFrame.
    """
    try:
        from sklearn.impute import KNNImputer
    except Exception as e:
        raise ImportError("KNN imputation requires scikit-learn.") from e
    cols = _select_numeric_targets(df, columns)
    if not cols:
        return df.copy(), ImputationReport(method="knn", columns=[])
    out = df.copy()
    imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights)
    arr = imputer.fit_transform(out[cols].astype(float))
    out[cols] = arr
    rep = ImputationReport(method="knn", columns=cols,
                            params={"n_neighbors": n_neighbors,
                                    "weights": weights})
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_iterative(df: pd.DataFrame, *,
                      max_iter: int = 10,
                      random_state: int = 0,
                      columns: Optional[Sequence[str]] = None
                      ) -> tuple[pd.DataFrame, ImputationReport]:
    """MICE-style iterative imputation via :class:`sklearn.impute.IterativeImputer`.

    Each column with missing values is modelled as a function of the others
    (BayesianRidge by default) in repeated round-robin passes.
    """
    try:
        # Enable IterativeImputer (still experimental in sklearn)
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
    except Exception as e:
        raise ImportError("Iterative imputation requires scikit-learn.") from e
    cols = _select_numeric_targets(df, columns)
    if not cols:
        return df.copy(), ImputationReport(method="iterative", columns=[])
    out = df.copy()
    imputer = IterativeImputer(max_iter=max_iter, random_state=random_state)
    arr = imputer.fit_transform(out[cols].astype(float))
    out[cols] = arr
    rep = ImputationReport(method="iterative", columns=cols,
                            params={"max_iter": max_iter,
                                    "random_state": random_state})
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_regression(df: pd.DataFrame, target: str, *,
                       features: Optional[Sequence[str]] = None,
                       model: str = "ridge"
                       ) -> tuple[pd.DataFrame, ImputationReport]:
    """Single-target regression imputation: fit a model on rows where
    ``target`` is observed, predict for rows where it's missing.

    ``model`` can be ``"ridge"`` (default), ``"linear"`` or
    ``"random_forest"``.
    """
    if target not in df.columns:
        raise KeyError(f"target {target!r} not in DataFrame columns.")
    if features is None:
        features = [c for c in df.select_dtypes(include="number").columns
                     if c != target]
    feats = [c for c in features if c in df.columns and c != target]
    out = df.copy()
    obs = out[out[target].notna()]
    miss = out[out[target].isna()]
    rep = ImputationReport(method=f"regression-{model}",
                            columns=[target],
                            params={"features": feats, "model": model})
    if miss.empty or obs.empty or not feats:
        rep.n_imputed_per_column[target] = 0
        return out, rep
    # Need rows in obs with all features observed
    obs_clean = obs.dropna(subset=feats)
    if obs_clean.empty:
        rep.n_imputed_per_column[target] = 0
        return out, rep
    try:
        if model == "linear":
            from sklearn.linear_model import LinearRegression as _M
            est = _M()
        elif model == "random_forest":
            from sklearn.ensemble import RandomForestRegressor as _M
            est = _M(n_estimators=100, random_state=0)
        else:  # ridge default
            from sklearn.linear_model import Ridge as _M
            est = _M()
    except Exception as e:
        raise ImportError("Regression imputation requires scikit-learn.") from e
    est.fit(obs_clean[feats].astype(float), obs_clean[target].astype(float))
    # Predict only for missing-target rows where all features are present
    miss_clean = miss.dropna(subset=feats)
    preds = est.predict(miss_clean[feats].astype(float))
    out.loc[miss_clean.index, target] = preds
    rep.n_imputed_per_column[target] = int(len(miss_clean))
    return out, rep
