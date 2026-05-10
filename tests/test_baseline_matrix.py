"""Regression test against the verification baseline matrix.

This test re-runs every (model x dataset x params) combination that was
captured by ``verification/build_baselines.py`` and asserts that the
efficiency vector is bit-identical (within 1e-9 absolute tolerance) to
the committed baseline CSV.

If you intentionally change a model's behavior, regenerate the baselines:

    python verification/build_baselines.py

and commit the diff. Otherwise, treat any failure here as a real
regression.

The test is automatically skipped if no baselines have been built yet,
so a fresh checkout still passes -- maintainers who haven't generated
baselines locally won't see spurious failures.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

# Make the verification package importable
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "verification"))

from pydeax.experiment import Experiment   # noqa: E402

BASELINES_DIR = _REPO / "verification" / "baselines"
INDEX_PATH    = BASELINES_DIR / "_index.csv"

ATOL = 1e-9
RTOL = 1e-9


def _load_index() -> pd.DataFrame:
    if not INDEX_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(INDEX_PATH)


def _ok_rows() -> List[Dict[str, Any]]:
    idx = _load_index()
    if idx.empty:
        return []
    return idx[idx["status"] == "ok"].to_dict(orient="records")


_ROWS = _ok_rows()
_IDS = [r["slug"] for r in _ROWS]


@pytest.mark.skipif(not _ROWS, reason="No baselines built. Run "
                       "`python verification/build_baselines.py` first.")
@pytest.mark.parametrize("row", _ROWS, ids=_IDS)
def test_baseline_matches(row: Dict[str, Any]) -> None:
    """Re-run a captured combination and compare to its golden baseline."""
    slug = row["slug"]
    summary_path = BASELINES_DIR / f"{slug}__summary.json"
    eff_path     = BASELINES_DIR / f"{slug}__efficiency.csv"

    if not summary_path.exists():
        pytest.skip(f"missing summary baseline {summary_path.name}")

    with open(summary_path) as f:
        meta = json.load(f)

    spec = {
        "name":  slug,
        "data":  {"source": "builtin", "name": meta["dataset"]},
        "roles": _resolve_roles_for(meta["dataset"]),
        "model": meta["model_spec"],
        "reproducibility": {"seed": 0},
    }

    exp = Experiment.from_dict(spec)
    result = exp.run()

    # Compare efficiency vector if the original had one
    if eff_path.exists() and result.efficiency is not None:
        baseline = pd.read_csv(eff_path, index_col=0)["efficiency"].to_numpy(float)
        live     = result.efficiency.to_numpy(float)
        assert len(live) == len(baseline), (
            f"length mismatch for {slug}: got {len(live)}, "
            f"expected {len(baseline)}")
        # Compare only finite positions in both vectors
        mask = np.isfinite(live) & np.isfinite(baseline)
        assert (~mask).sum() == (~np.isfinite(baseline)).sum(), (
            f"NaN pattern changed for {slug}")
        diff     = np.abs(live[mask] - baseline[mask])
        rel_diff = diff / np.maximum(np.abs(baseline[mask]), 1e-12)
        max_abs  = float(diff.max()) if diff.size else 0.0
        max_rel  = float(rel_diff.max()) if rel_diff.size else 0.0
        ok = (max_abs <= ATOL) or (max_rel <= RTOL)
        assert ok, (f"{slug}: max|diff|={max_abs:.3e}, "
                       f"max relative={max_rel:.3e} exceeds tolerance "
                       f"(atol={ATOL}, rtol={RTOL})")


def _resolve_roles_for(dataset: str) -> Dict[str, Any]:
    """Inline copy of the manifest -> roles translation, kept independent
    of the verification package so the test stays self-contained."""
    from dataset_manifest import MANIFEST     # imported lazily
    spec = MANIFEST[dataset]
    roles: Dict[str, Any] = {
        "dmu":     "DMU",
        "inputs":  list(spec["inputs"]),
        "outputs": list(spec["outputs"]),
    }
    if spec.get("intermediates"):
        roles["intermediates"] = list(spec["intermediates"])
    if spec.get("time"):
        roles["time"] = spec["time"]
    if spec.get("group"):
        roles["group"] = spec["group"]
    return roles
