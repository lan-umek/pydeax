"""Panel-aware imputation: fill missing values *within* each DMU."""
from __future__ import annotations
from typing import Optional, Sequence, List
import pandas as pd

from .core import ImputationReport, _select_numeric_targets, _record_imputed


def _check_panel(df: pd.DataFrame, dmu_col: str, time_col: str):
    if dmu_col not in df.columns:
        raise KeyError(f"dmu_col {dmu_col!r} not in DataFrame columns.")
    if time_col not in df.columns:
        raise KeyError(f"time_col {time_col!r} not in DataFrame columns.")


def _sorted_panel(df: pd.DataFrame, dmu_col: str, time_col: str) -> pd.DataFrame:
    return df.sort_values([dmu_col, time_col]).copy()


def impute_panel_ffill(df: pd.DataFrame, dmu_col: str, time_col: str, *,
                        columns: Optional[Sequence[str]] = None,
                        ) -> tuple[pd.DataFrame, ImputationReport]:
    """Forward-fill missing values within each DMU panel (sorted by time)."""
    _check_panel(df, dmu_col, time_col)
    cols = [c for c in _select_numeric_targets(df, columns)
            if c not in (dmu_col, time_col)]
    out = _sorted_panel(df, dmu_col, time_col)
    out[cols] = out.groupby(dmu_col)[cols].ffill()
    rep = ImputationReport(method="panel_ffill", columns=cols,
                            params={"dmu_col": dmu_col, "time_col": time_col})
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_panel_bfill(df: pd.DataFrame, dmu_col: str, time_col: str, *,
                        columns: Optional[Sequence[str]] = None,
                        ) -> tuple[pd.DataFrame, ImputationReport]:
    """Backward-fill missing values within each DMU panel."""
    _check_panel(df, dmu_col, time_col)
    cols = [c for c in _select_numeric_targets(df, columns)
            if c not in (dmu_col, time_col)]
    out = _sorted_panel(df, dmu_col, time_col)
    out[cols] = out.groupby(dmu_col)[cols].bfill()
    rep = ImputationReport(method="panel_bfill", columns=cols,
                            params={"dmu_col": dmu_col, "time_col": time_col})
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_panel_linear(df: pd.DataFrame, dmu_col: str, time_col: str, *,
                         columns: Optional[Sequence[str]] = None,
                         limit_direction: str = "both",
                         ) -> tuple[pd.DataFrame, ImputationReport]:
    """Linear interpolation along time, *within* each DMU.

    Edge gaps (leading or trailing NaN) are not filled by default; pass
    ``limit_direction="both"`` (default) to also extrapolate by holding the
    nearest observed value.
    """
    _check_panel(df, dmu_col, time_col)
    cols = [c for c in _select_numeric_targets(df, columns)
            if c not in (dmu_col, time_col)]
    out = _sorted_panel(df, dmu_col, time_col)

    def _interp(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        for c in cols:
            g[c] = g[c].interpolate(method="linear",
                                     limit_direction=limit_direction)
        return g

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = (out.groupby(dmu_col, group_keys=False, sort=False)
                  .apply(_interp))
    rep = ImputationReport(method="panel_linear", columns=cols,
                            params={"dmu_col": dmu_col, "time_col": time_col,
                                    "limit_direction": limit_direction})
    _record_imputed(rep, df, out, cols)
    return out, rep


def impute_panel_mean(df: pd.DataFrame, dmu_col: str, *,
                       columns: Optional[Sequence[str]] = None,
                       ) -> tuple[pd.DataFrame, ImputationReport]:
    """Replace NaN with the within-DMU mean (across time).

    Useful when only a few periods are missing per DMU; the DMU's own
    centre is usually closer than the global mean.
    """
    if dmu_col not in df.columns:
        raise KeyError(f"dmu_col {dmu_col!r} not in DataFrame columns.")
    cols = [c for c in _select_numeric_targets(df, columns) if c != dmu_col]
    out = df.copy()
    out[cols] = (out.groupby(dmu_col)[cols]
                     .transform(lambda s: s.fillna(s.mean())))
    rep = ImputationReport(method="panel_mean", columns=cols,
                            params={"dmu_col": dmu_col})
    _record_imputed(rep, df, out, cols)
    return out, rep
