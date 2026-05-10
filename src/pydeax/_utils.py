"""Internal helpers — input validation, naming, etc."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, List
import numpy as np
import pandas as pd


def _as_2d(arr, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1- or 2-D, got shape {a.shape}")
    return a


def validate_io(inputs, outputs, allow_negative: bool = False
                ) -> Tuple[np.ndarray, np.ndarray]:
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("inputs and outputs must have the same number of DMUs (rows).")
    if not allow_negative and ((X < 0).any() or (Y < 0).any()):
        raise ValueError("Negative values found. Use a model that handles them "
                         "(e.g. range-directional, modified SBM).")
    return X, Y


def default_names(n: int, prefix: str = "DMU") -> List[str]:
    return [f"{prefix}{i+1}" for i in range(n)]


def names_from(arr, prefix: str, given: Optional[Sequence[str]] = None) -> List[str]:
    n = arr.shape[1] if arr.ndim == 2 else len(arr)
    if given is not None:
        if len(given) != n:
            raise ValueError(f"Expected {n} {prefix} names, got {len(given)}")
        return list(given)
    return [f"{prefix}{i+1}" for i in range(n)]


def from_dataframe(df: pd.DataFrame, input_cols: Sequence[str],
                   output_cols: Sequence[str],
                   intermediate_cols: Optional[Sequence[str]] = None
                   ) -> dict:
    """Convert a wide DataFrame into the arrays the models expect."""
    out = {
        "inputs": df[list(input_cols)].to_numpy(float),
        "outputs": df[list(output_cols)].to_numpy(float),
        "input_names": list(input_cols),
        "output_names": list(output_cols),
        "dmu_names": list(df.index.astype(str)) if not df.index.equals(pd.RangeIndex(len(df))) else default_names(len(df)),
    }
    if intermediate_cols:
        out["intermediates"] = df[list(intermediate_cols)].to_numpy(float)
        out["intermediate_names"] = list(intermediate_cols)
    return out
