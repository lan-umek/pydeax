"""General variable transformations: log, sqrt, standardize, normalize, etc."""
from __future__ import annotations
from typing import Optional, Sequence, List, Tuple
import math
import numpy as np
import pandas as pd

from .report import PreprocessReport
from .negative import _numeric_cols


def transform_log(df: pd.DataFrame, *,
                   columns: Optional[Sequence[str]] = None,
                   base: str = "e",
                   shift: float = 0.0,
                   ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Apply ``log(x + shift)`` per column. ``base`` is ``"e"``, ``"10"``
    or ``"2"``. Requires ``x + shift > 0`` for every cell.
    """
    cols = _numeric_cols(df, columns)
    out = df.copy()
    if base == "e":
        f = np.log
    elif base in ("10", 10):
        f = np.log10
    elif base in ("2", 2):
        f = np.log2
    else:
        raise ValueError("base must be 'e', '10' or '2'.")
    for c in cols:
        x = out[c].astype(float) + shift
        if (x <= 0).any():
            raise ValueError(
                f"Column {c!r} contains values <= 0 after adding shift={shift}. "
                f"Translate first or increase shift.")
        out[c] = f(x)
    rep = PreprocessReport(
        method=f"log_base{base}",
        columns=cols,
        params={"base": base, "shift": shift},
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
    )
    return out, rep


def transform_sqrt(df: pd.DataFrame, *,
                    columns: Optional[Sequence[str]] = None
                    ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Apply ``sqrt(x)`` per column. Requires ``x >= 0``."""
    cols = _numeric_cols(df, columns)
    out = df.copy()
    for c in cols:
        if (out[c] < 0).any():
            raise ValueError(f"Column {c!r} has negative values; "
                              "translate or absolute first.")
        out[c] = np.sqrt(out[c].astype(float))
    rep = PreprocessReport(
        method="sqrt",
        columns=cols,
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
    )
    return out, rep


def transform_standardize(df: pd.DataFrame, *,
                            columns: Optional[Sequence[str]] = None
                            ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Z-score: ``(x - mean) / std`` per column.

    Result has zero mean and unit variance. NOTE: produces negative values,
    so this is *not* compatible with classical CCR/BCC. Use it before
    composite-indicator workflows or before models that handle negatives
    (RDM, modified SBM).
    """
    cols = _numeric_cols(df, columns)
    out = df.copy()
    for c in cols:
        s = out[c].astype(float)
        sd = float(s.std(ddof=0))
        if sd == 0 or math.isnan(sd):
            continue
        out[c] = (s - float(s.mean())) / sd
    rep = PreprocessReport(
        method="standardize_z",
        columns=cols,
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes="Result has negatives - use rdm/modified_sbm or composite "
              "indicators downstream.",
    )
    return out, rep


def transform_normalize(df: pd.DataFrame, *,
                          columns: Optional[Sequence[str]] = None,
                          method: str = "minmax",
                          eps: float = 0.0
                          ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Scale columns to [0, 1] (``minmax``) or to unit max (``maxdiv``).

    ``minmax``: ``(x - min) / (max - min)`` plus ``eps`` to avoid zeros.
    ``maxdiv``: ``x / max`` (preserves origin).
    """
    cols = _numeric_cols(df, columns)
    out = df.copy()
    for c in cols:
        s = out[c].astype(float)
        if method == "minmax":
            lo, hi = float(s.min()), float(s.max())
            if hi == lo:
                continue
            out[c] = (s - lo) / (hi - lo) + eps
        elif method == "maxdiv":
            mx = float(s.abs().max())
            if mx == 0:
                continue
            out[c] = s / mx
        else:
            raise ValueError("method must be 'minmax' or 'maxdiv'.")
    rep = PreprocessReport(
        method=f"normalize_{method}",
        columns=cols,
        params={"method": method, "eps": eps},
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
    )
    return out, rep


def transform_winsorize(df: pd.DataFrame, *,
                          columns: Optional[Sequence[str]] = None,
                          lower: float = 0.01, upper: float = 0.99
                          ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Cap each column at the ``lower`` and ``upper`` quantiles."""
    cols = _numeric_cols(df, columns)
    out = df.copy()
    for c in cols:
        s = out[c].astype(float)
        lo = float(s.quantile(lower))
        hi = float(s.quantile(upper))
        out[c] = s.clip(lower=lo, upper=hi)
    rep = PreprocessReport(
        method="winsorize",
        columns=cols,
        params={"lower": lower, "upper": upper},
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes=f"Quantile clipping at [{lower}, {upper}].",
    )
    return out, rep


def apply_expression(df: pd.DataFrame, column: str, expr: str, *,
                       new_column: Optional[str] = None
                       ) -> Tuple[pd.DataFrame, PreprocessReport]:
    """Evaluate a numpy expression on a column.

    The expression can reference ``x`` (the column as a numpy float array),
    ``np`` (numpy module), and ``pd`` (pandas module). Examples:

    * ``"x + 100"``                -> add 100
    * ``"np.log1p(x)"``            -> log(1 + x)
    * ``"x ** 2"``                 -> square
    * ``"np.where(x < 0, 0, x)"``  -> clip negatives to zero

    The result is written back to ``column`` unless ``new_column`` is given.
    """
    if column not in df.columns:
        raise KeyError(f"column {column!r} not in DataFrame.")
    out = df.copy()
    x = out[column].astype(float).to_numpy()
    safe_globals = {"__builtins__": {}, "np": np, "pd": pd, "abs": abs,
                     "min": min, "max": max}
    try:
        result = eval(expr, safe_globals, {"x": x})
    except Exception as e:
        raise ValueError(f"Failed to evaluate expression: {e}") from e
    target = new_column or column
    out[target] = result
    rep = PreprocessReport(
        method="apply_expression",
        columns=[column],
        params={"expr": expr, "target": target},
        n_rows_before=len(df), n_rows_after=len(out),
        n_cols_before=len(df.columns), n_cols_after=len(out.columns),
        notes=f"{target} = {expr}",
    )
    return out, rep
