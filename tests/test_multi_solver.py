"""Multi-solver consistency: same LP, different solvers, same answer.

Solves the canonical CCR/BCC envelopment LP with three independent
LP solvers (pydeax/CBC, scipy HiGHS-IPM, scipy HiGHS-DS) and asserts
they all converge to the same efficiency vector.

Why this is different from `test_cross_validation.py`:
* `test_cross_validation` proves the *result* is right by comparing
  pydeax against an entirely independent re-implementation.
* `test_multi_solver` proves the *LP solver* is not introducing
  artefacts: three different LP back-ends on the *same* LP must agree.

Tolerance: 1e-3 absolute / relative -- generous to absorb the
documented sherman_gold_1985 case (CBC vs HiGHS picks slightly
different vertices on a near-degenerate LP).
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "verification"))
sys.path.insert(0, str(_REPO / "cross_validation"))

from dataset_manifest import MANIFEST                       # noqa: E402
from pydeax import datasets as _ds, ccr, bcc                # noqa: E402
from multi_solver_check import _solve_with                  # noqa: E402


_DATASETS = [d for d in sorted(MANIFEST)
              if not MANIFEST[d].get("time")
              and not MANIFEST[d].get("intermediates")]

_RUNS = [
    ("ccr_input",  "input",  "crs", lambda X, Y: ccr(X, Y, orientation="input").efficiency),
    ("ccr_output", "output", "crs", lambda X, Y: ccr(X, Y, orientation="output").efficiency),
    ("bcc_input",  "input",  "vrs", lambda X, Y: bcc(X, Y, orientation="input").efficiency),
    ("bcc_output", "output", "vrs", lambda X, Y: bcc(X, Y, orientation="output").efficiency),
]


def _load(ds: str) -> Tuple[np.ndarray, np.ndarray]:
    spec = MANIFEST[ds]
    df = getattr(_ds, f"load_{ds}")()
    if hasattr(df, "reset_index") and df.index.name == "DMU":
        df = df.reset_index()
    return (df[list(spec["inputs"])].to_numpy(float),
            df[list(spec["outputs"])].to_numpy(float))


_PARAMS = [(d, tag, ori, rts, fn)
            for d in _DATASETS
            for (tag, ori, rts, fn) in _RUNS]
_IDS = [f"{d}__{tag}" for d, tag, _, _, _ in _PARAMS]


@pytest.mark.parametrize("ds,tag,orientation,rts,pyd_fn",
                            _PARAMS, ids=_IDS)
def test_three_solvers_agree(ds: str, tag: str, orientation: str,
                                rts: str, pyd_fn) -> None:
    """pydeax/CBC, scipy HiGHS-IPM and HiGHS-DS must all return the
    same efficiency vector to 1e-3 relative tolerance."""
    X, Y = _load(ds)
    e_pyd = np.asarray(pyd_fn(X, Y), dtype=float)
    e_ipm = _solve_with("highs-ipm", X, Y, orientation=orientation, rts=rts)
    e_ds  = _solve_with("highs-ds",  X, Y, orientation=orientation, rts=rts)

    def _max_rel(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if not m.any():
            return 0.0
        diff = np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1e-12)
        return float(diff.max())

    r_pyd_ipm = _max_rel(e_pyd, e_ipm)
    r_pyd_ds  = _max_rel(e_pyd, e_ds)
    r_ipm_ds  = _max_rel(e_ipm, e_ds)
    worst = max(r_pyd_ipm, r_pyd_ds, r_ipm_ds)
    assert worst <= 1e-3, (
        f"solvers disagree on {ds}/{tag}: "
        f"pyd-ipm={r_pyd_ipm:.2e}, pyd-ds={r_pyd_ds:.2e}, "
        f"ipm-ds={r_ipm_ds:.2e}"
    )
