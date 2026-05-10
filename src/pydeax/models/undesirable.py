"""
Undesirable outputs — Seiford & Zhu (2002) directional approach.

Given desirable outputs Y_g and undesirable outputs Y_b, we transform
Y_b -> Y_b' = -Y_b + w   (with w large enough that all entries are positive)
and run a BCC model on (X, [Y_g, Y_b']).
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
from .._utils import validate_io
from .radial import bcc


def undesirable_sz(inputs, desirable_outputs, undesirable_outputs, *,
                   orientation: str = "output",
                   dmu_names: Optional[Sequence[str]] = None,
                   input_names: Optional[Sequence[str]] = None,
                   output_names: Optional[Sequence[str]] = None,
                   solver: Optional[str] = None):
    """Seiford–Zhu treatment of undesirable outputs."""
    X, Yg = validate_io(inputs, desirable_outputs)
    Yb = np.asarray(undesirable_outputs, float)
    if Yb.ndim == 1:
        Yb = Yb.reshape(-1, 1)
    if Yb.shape[0] != X.shape[0]:
        raise ValueError("undesirable_outputs has wrong number of rows.")

    w = Yb.max(axis=0) + 1.0
    Yb_t = -Yb + w
    Y = np.hstack([Yg, Yb_t])

    out_names = list(output_names) if output_names else \
                [f"yg{i+1}" for i in range(Yg.shape[1])] + \
                [f"yb{i+1}" for i in range(Yb.shape[1])]
    res = bcc(X, Y, orientation=orientation,
              dmu_names=dmu_names, input_names=input_names,
              output_names=out_names, solver=solver)
    res.model = "BCC + Seiford-Zhu undesirable"
    res.extra["transform_constants"] = w
    return res


__all__ = ["undesirable_sz"]
