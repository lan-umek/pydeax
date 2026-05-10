"""Methods for handling negative values so classical DEA models can be used."""
from __future__ import annotations
from typing import Optional, Sequence, List, Tuple
import numpy as np
import pandas as pd

from .report import PreprocessReport


def _numeric_cols(df: pd.DataFrame,
                   columns: Optional[Sequence[str]] = None) -> List[str]:
    if columns is None:
        return list(df.select_dtypes(include="number").columns)
    return [c for c in columns if c in df.columns
            and pd.api.types.is_numeric_dtype(df[c])]


def negative_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column summary of negative values.

    Columns: ``column``, ``min``, ``max``, ``n_negative``, ``pct_negative``,
    ``has_zero``, ``dtype``. Sorted by descending ``n_negative``.
    """
    rows = []
    n = len(df)
    for c in df.select_dtypes(include="number").columns:
        s = df[c]
        n_neg = int((s < 0).sum())
        rows.append({
            "column":       c,
            "min":          float(s.min(skipna=True)),
            "max":          float(s.max(skipna=True)),
            "n_negative":   n_neg,
            "pct_negative": (n_neg / n * 100.0) if n else 0.0,
            "has_zero":     bool(((s == 0).any())),
            "dtype":        str(s.dtype),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("n_negative", ascending=False).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Translation: x_new = x - min(x) + eps  (per column)
# ---------------------------------------------------------------------------
def translate_to_positive(df: pd.DataFrame, *,
                           columns: Optional[Sequence[str]] = None,
                           eps: float = 1.0,
                           only_if_negative: bool = True
                           ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Per-column translation that makes all values >= eps.

    For each target column ``c``: ``c_new = c - min(c) + eps``. The shift
    ``-min(c) + eps`` is recorded in the report for reproducibility.

    By default, columns that are already non-negative are left alone.
    """
    cols = _numeric_cols(df, columns)
    out = df.copy()
    shifts = {}
    touched = []
    for c in cols:
        if only_if_negative and (out[c].min(skipna=True) >= 0):
            continue
        m = float(out[c].min(skipna=True))
        shift = -m + eps
        out[c] = out[c] + shift
        shifts[c] = shift
        touched.append(c)
    rep = PreprocessReport(
        method="translate_to_positive",
        columns=touched,
        params={"eps": eps, "only_if_negative": only_if_negative,
                "shifts_per_column": shifts},
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes=f"Shift values: " +
              ", ".join(f"{c}+{v:+.4g}" for c, v in shifts.items()),
    )
    return out, rep


def shift_by_constant(df: pd.DataFrame, value: float, *,
                       columns: Optional[Sequence[str]] = None
                       ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Add the same ``value`` to every cell in ``columns``."""
    cols = _numeric_cols(df, columns)
    out = df.copy()
    for c in cols:
        out[c] = out[c] + value
    rep = PreprocessReport(
        method="shift_by_constant",
        columns=cols,
        params={"value": value},
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes=f"Added {value:+.4g} to {len(cols)} column(s).",
    )
    return out, rep


def absolute_values(df: pd.DataFrame, *,
                     columns: Optional[Sequence[str]] = None
                     ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Replace each value by its absolute value. Use cautiously - changes
    interpretation, since a deficit of -100 becomes the same as a surplus
    of +100.
    """
    cols = _numeric_cols(df, columns)
    out = df.copy()
    for c in cols:
        out[c] = out[c].abs()
    rep = PreprocessReport(
        method="absolute_values",
        columns=cols,
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes="WARNING: |x| collapses sign information.",
    )
    return out, rep


# ---------------------------------------------------------------------------
# Sign split: split each (signed) column into positive part and (negated)
# negative part. Useful for the Semi-Oriented Radial Measure (Emrouznejad
# et al. 2010) and related approaches.
# ---------------------------------------------------------------------------
def sign_split(df: pd.DataFrame, *,
                columns: Optional[Sequence[str]] = None,
                pos_suffix: str = "_pos", neg_suffix: str = "_neg"
                ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Split each numeric column ``c`` into:

        c_pos = max(c, 0)        and        c_neg = max(-c, 0)

    Both parts are non-negative; their difference reproduces the original.
    Useful as a preprocessing step before classical DEA on data that mixes
    positive and negative observations.
    """
    cols = _numeric_cols(df, columns)
    out = df.copy()
    new_cols = []
    for c in cols:
        out[c + pos_suffix] = out[c].clip(lower=0)
        out[c + neg_suffix] = (-out[c]).clip(lower=0)
        new_cols.append(c + pos_suffix); new_cols.append(c + neg_suffix)
    # Drop original signed columns
    out = out.drop(columns=cols)
    rep = PreprocessReport(
        method="sign_split",
        columns=cols,
        params={"new_columns": new_cols, "pos_suffix": pos_suffix,
                "neg_suffix": neg_suffix},
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes=f"Replaced {len(cols)} signed column(s) with {len(new_cols)} "
              f"non-negative parts.",
    )
    return out, rep


# ---------------------------------------------------------------------------
# Drop columns / rows that contain negatives
# ---------------------------------------------------------------------------
def drop_negative_columns(df: pd.DataFrame, *,
                            columns: Optional[Sequence[str]] = None
                            ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Drop any column whose minimum value is negative."""
    cols = _numeric_cols(df, columns)
    to_drop = [c for c in cols if df[c].min(skipna=True) < 0]
    out = df.drop(columns=to_drop)
    rep = PreprocessReport(
        method="drop_negative_columns",
        columns=to_drop,
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes=f"Dropped {len(to_drop)} column(s) that had negative values.",
    )
    return out, rep


def drop_negative_rows(df: pd.DataFrame, *,
                        columns: Optional[Sequence[str]] = None
                        ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Drop rows where any of the target ``columns`` is negative."""
    cols = _numeric_cols(df, columns)
    if not cols:
        return df.copy(), PreprocessReport(method="drop_negative_rows",
                                              n_rows_before=len(df),
                                              n_rows_after=len(df),
                                              n_cols_before=len(df.columns),
                                              n_cols_after=len(df.columns))
    mask = (df[cols] < 0).any(axis=1)
    out = df.loc[~mask].reset_index(drop=True)
    rep = PreprocessReport(
        method="drop_negative_rows",
        columns=cols,
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes=f"Dropped {int(mask.sum())} row(s) with any negative in "
              f"{len(cols)} column(s).",
    )
    return out, rep
