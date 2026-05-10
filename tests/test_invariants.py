"""Verify mathematical invariants of DEA models on every bundled dataset.

Each invariant is a *theorem* from the DEA literature. If one fails,
there is a real bug or a numerical instability worth investigating.
The test is parametrised across (dataset, invariant_function).

Known violations (filed as issues, see verification/KNOWN_ISSUES.md)
are marked xfail so they don't break CI but stay visible.
"""
from __future__ import annotations
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "verification"))

from dataset_manifest import MANIFEST                # noqa: E402
from invariants import ALL_INVARIANTS               # noqa: E402

import pandas as pd                                  # noqa: E402
from pydeax import datasets as _ds                   # noqa: E402


# Cross-section datasets only -- panel invariants are different
_DATASETS = [d for d in sorted(MANIFEST) if not MANIFEST[d].get("time")]


# Invariants that are flaky on some datasets due to LP solver scaling.
# Tracked in verification/KNOWN_ISSUES.md. Empty after #100 (CSW) and
# #103 (CCR/BCC/NIRS/NDRS) column-rescaling fixes -- all 17 invariants
# now pass on every dataset to LP-solver precision.
_KNOWN_FLAKY: set = set()


def _load(dataset: str):
    spec = MANIFEST[dataset]
    loader = getattr(_ds, f"load_{dataset}")
    df = loader()
    if hasattr(df, "reset_index") and df.index.name == "DMU":
        df = df.reset_index()
    X = df[list(spec["inputs"])].to_numpy(float)
    Y = df[list(spec["outputs"])].to_numpy(float)
    return X, Y


_PARAMS = [(d, fn) for d in _DATASETS for fn in ALL_INVARIANTS]
_IDS    = [f"{d}__{fn.__name__}" for d, fn in _PARAMS]


@pytest.mark.parametrize("dataset,invariant_fn", _PARAMS, ids=_IDS)
def test_invariant(dataset: str, invariant_fn) -> None:
    """Run one invariant on one dataset; assert all sub-checks pass."""
    if (dataset, invariant_fn.__name__) in _KNOWN_FLAKY:
        pytest.xfail("known LP solver scaling issue, see "
                       "verification/KNOWN_ISSUES.md")
    X, Y = _load(dataset)
    results = invariant_fn(X, Y)
    failures = [r for r in results if not r.ok]
    assert not failures, (
        "violations:\n  " +
        "\n  ".join(f"{r.name}: {r.detail}" for r in failures)
    )
