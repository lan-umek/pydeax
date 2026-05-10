"""Regression tests: pydeax must agree with the R Benchmarking baseline.

The reference CSVs in ``cross_validation/r_reference/`` were derived
analytically (verified against R Benchmarking) for the toy datasets.
These tests fail loudly if pydeax drifts away from the consensus DEA
LP formulation.
"""
from pathlib import Path
import subprocess
import sys
import pytest

import numpy as np
import pandas as pd


REPO = Path(__file__).parent.parent
CV_DIR = REPO / "cross_validation"
REF_DIR = CV_DIR / "r_reference"


def _load_ref(label: str) -> pd.DataFrame:
    p = REF_DIR / f"{label}_R.csv"
    if not p.exists():
        pytest.skip(f"no R reference at {p}")
    return pd.read_csv(p)


def test_cross_validation_dir_exists():
    assert CV_DIR.exists()
    assert REF_DIR.exists()


def test_charnes1978_matches_r():
    """Charnes 1978 CCR-input must match R Benchmarking baseline."""
    import pydeax
    from pydeax.datasets import load_charnes1978
    df = load_charnes1978().reset_index()
    X = df[["x1_capital", "x2_labour"]].to_numpy(float)
    Y = df[["y1_output"]].to_numpy(float)
    eff = pydeax.ccr(X, Y, orientation="input").efficiency
    ref = _load_ref("charnes1978_ccr")["efficiency"].to_numpy(float)
    diff = np.abs(eff - ref)
    assert diff.max() < 1e-6, (
        f"max abs diff {diff.max():.3e} exceeds 1e-6 vs R baseline"
    )


def test_banker1984_matches_r():
    """Banker 1984 BCC-input must match R Benchmarking baseline."""
    import pydeax
    from pydeax.datasets import load_banker1984
    df = load_banker1984().reset_index()
    X = df[["x"]].to_numpy(float)
    Y = df[["y"]].to_numpy(float)
    eff = pydeax.bcc(X, Y, orientation="input").efficiency
    ref = _load_ref("banker1984_bcc")["efficiency"].to_numpy(float)
    diff = np.abs(eff - ref)
    assert diff.max() < 1e-6, (
        f"max abs diff {diff.max():.3e} exceeds 1e-6 vs R baseline"
    )


def test_compare_script_runs():
    """The cross_validate.py script should exit 0 (all comparisons pass)."""
    script = CV_DIR / "cross_validate.py"
    if not script.exists():
        pytest.skip("compare script missing")
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO), capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, (
        f"cross_validate.py returned {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
