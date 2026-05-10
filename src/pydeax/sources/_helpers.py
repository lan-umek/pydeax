"""Helpers for turning long-format API DataFrames into DEA-ready inputs."""

from __future__ import annotations
from typing import Dict, List, Optional
import pandas as pd


def build_dea_input(long_df: pd.DataFrame, *, dmu_col: str, indicator_col: str,
                    value_col: str = "value", year: Optional[int] = None,
                    year_col: str = "year",
                    role: Optional[Dict[str, str]] = None) -> dict:
    """Pivot a long-format DataFrame into wide format and split by role.

    Parameters
    ----------
    long_df :
        DataFrame with at least DMU, indicator and value columns.
    dmu_col :
        Column with the DMU identifier (e.g. ``"country_code"``).
    indicator_col :
        Column with the indicator name (e.g. ``"indicator"``).
    value_col :
        Column with the numeric value.
    year :
        Optional filter for a specific year.
    role :
        Mapping ``indicator -> 'input' | 'output' | 'intermediate'``.

    Returns
    -------
    dict with keys ``inputs``, ``outputs`` (and optionally ``intermediates``),
    each a wide pandas DataFrame indexed by DMU.
    """
    df = long_df.copy()
    if year is not None and year_col in df.columns:
        df = df[df[year_col] == year]
    wide = df.pivot_table(index=dmu_col, columns=indicator_col, values=value_col,
                          aggfunc="first")
    if role is None:
        return {"data": wide}
    out: Dict[str, pd.DataFrame] = {"inputs": wide[[c for c, r in role.items()
                                                    if r == "input" and c in wide.columns]],
                                     "outputs": wide[[c for c, r in role.items()
                                                      if r == "output" and c in wide.columns]]}
    inter = [c for c, r in role.items() if r == "intermediate" and c in wide.columns]
    if inter:
        out["intermediates"] = wide[inter]
    return out


__all__ = ["build_dea_input"]
