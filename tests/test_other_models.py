"""Tests for non-radial, multi-stage and fuzzy models."""

import numpy as np
import pytest

from pydeax import (sbm, additive, ddf, super_efficiency, cross_efficiency,
                    two_stage_relational, fuzzy_alpha_cut, malmquist,
                    window_analysis)
from pydeax.datasets import load_charnes1981, load_banks


def test_sbm_runs_and_in_unit_interval():
    df = load_charnes1981()
    X = df[["x1", "x2"]].to_numpy(float)
    Y = df[["y1", "y2"]].to_numpy(float)
    res = sbm(X, Y, rts="crs")
    eff = res.efficiency[~np.isnan(res.efficiency)]
    assert (eff >= -1e-6).all() and (eff <= 1 + 1e-6).all()


def test_additive_score_is_zero_for_efficient():
    """For an efficient DMU, the additive score (sum of slacks) is zero."""
    X = np.array([[1, 2], [2, 3], [3, 4]], float)
    Y = np.array([[1], [2], [3]], float)
    res = additive(X, Y, rts="crs")
    # First DMU is on the CRS ray and efficient
    assert res.efficiency.min() == pytest.approx(0.0, abs=1e-6)


def test_super_efficiency_can_exceed_one():
    df = load_charnes1981()
    X = df[["x1", "x2", "x3"]].to_numpy(float)
    Y = df[["y1", "y2"]].to_numpy(float)
    res = super_efficiency(X, Y, orientation="input")
    # at least one DMU should have super-efficiency > 1 (or +inf)
    finite = np.isfinite(res.efficiency)
    assert ((res.efficiency[finite] > 1 - 1e-6) | (~finite)).any()


def test_cross_efficiency_matrix_shape():
    df = load_charnes1981()
    X = df[["x1", "x2"]].to_numpy(float)
    Y = df[["y1"]].to_numpy(float)
    res = cross_efficiency(X, Y, secondary="benevolent")
    assert res.extra["cross_matrix"].shape == (12, 12)


def test_two_stage_relational_decomposition():
    df = load_banks()
    X = df[["x_deposits", "x_labour"]].to_numpy(float)
    Z = df[["z_loans"]].to_numpy(float)
    Y = df[["y_revenue"]].to_numpy(float)
    res = two_stage_relational(X, Z, Y, dmu_names=df.index.tolist())
    e1 = res.extra["stage1_efficiency"]
    e2 = res.extra["stage2_efficiency"]
    overall = res.efficiency
    # overall should be approx product of stage efficiencies (Kao-Hwang relational)
    assert np.allclose(overall, e1 * e2, atol=1e-3, equal_nan=True)


def test_fuzzy_alpha_cut_returns_interval():
    df = load_charnes1981()
    X = df[["x1", "x2"]].to_numpy(float)
    Y = df[["y1"]].to_numpy(float)
    Xf = np.stack([0.95 * X, X, 1.05 * X], axis=-1)
    Yf = np.stack([0.95 * Y, Y, 1.05 * Y], axis=-1)
    res = fuzzy_alpha_cut(Xf, Yf, alpha=0.5)
    assert (res.extra["eff_lower"] <= res.extra["eff_upper"] + 1e-6).all()


def test_malmquist_two_periods():
    rng = np.random.default_rng(0)
    n = 6
    X1 = rng.uniform(1, 5, size=(n, 2)); Y1 = rng.uniform(1, 5, size=(n, 1))
    X2 = X1 * rng.uniform(0.9, 1.1, size=(n, 2))
    Y2 = Y1 * rng.uniform(0.95, 1.15, size=(n, 1))
    mres = malmquist([X1, X2], [Y1, Y2])
    assert mres.mi.shape == (n, 1)
    assert mres.ec.shape == (n, 1)
    assert mres.tc.shape == (n, 1)


def test_window_analysis_shape():
    rng = np.random.default_rng(1)
    n = 5
    panels_x = [rng.uniform(1, 5, size=(n, 2)) for _ in range(4)]
    panels_y = [rng.uniform(1, 5, size=(n, 1)) for _ in range(4)]
    df = window_analysis(panels_x, panels_y, window=3, model="ccr")
    # 4 periods, window 3 -> 2 windows × 3 periods × n DMUs = 30 rows
    assert len(df) == 2 * 3 * n
