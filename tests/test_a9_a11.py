"""Tests for game cross-efficiency, imprecise DEA, super-SBM."""
import numpy as np
import pytest

from pydeax import (game_cross_efficiency, maverick_index,
                     imprecise_dea, super_sbm, ccr, sbm)


@pytest.fixture
def simple_data():
    X = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 3.0],
                  [4.0, 6.0],
                  [5.0, 5.0]])
    Y = np.array([[2.0], [4.0], [5.0], [4.0], [6.0]])
    return X, Y


# ===================== A9: game cross-efficiency
def test_game_cross_runs(simple_data):
    X, Y = simple_data
    res = game_cross_efficiency(X, Y, max_iter=5, tol=1e-3)
    assert res["efficiency"].shape == (5,)
    assert res["cross_matrix"].shape == (5, 5)
    assert res["iterations"] >= 1


def test_game_cross_in_zero_one(simple_data):
    X, Y = simple_data
    res = game_cross_efficiency(X, Y, max_iter=5, tol=1e-3)
    assert (res["efficiency"] >= -1e-6).all()
    assert (res["efficiency"] <= 1.0 + 1e-6).all()


def test_game_cross_at_most_ccr(simple_data):
    X, Y = simple_data
    res = game_cross_efficiency(X, Y, max_iter=5, tol=1e-3)
    # Game cross-efficiency cannot exceed each DMU's own CCR
    assert (res["efficiency"] <= res["ccr_efficiency"] + 1e-6).all()


def test_maverick_index_runs(simple_data):
    X, Y = simple_data
    res = maverick_index(X, Y)
    assert "maverick" in res and res["maverick"].shape == (5,)
    assert "self_eff" in res and "peer_eff" in res


def test_maverick_nonnegative_for_efficient(simple_data):
    """Self-rated efficiency >= peer rating, so M >= 0 for the efficient DMUs."""
    X, Y = simple_data
    res = maverick_index(X, Y)
    eff_idx = res["self_eff"] >= 0.999  # frontier DMUs
    if eff_idx.any():
        assert (res["maverick"][eff_idx] >= -1e-6).all()


# ===================== A10: imprecise DEA
def test_imprecise_runs(simple_data):
    X, Y = simple_data
    # 10% interval around point values
    XL = X * 0.9; XU = X * 1.1
    YL = Y * 0.9; YU = Y * 1.1
    res = imprecise_dea(XL, XU, YL, YU, rts="crs")
    assert res["efficiency_low"].shape == (5,)
    assert res["efficiency_high"].shape == (5,)


def test_imprecise_low_le_high(simple_data):
    X, Y = simple_data
    XL = X * 0.9; XU = X * 1.1
    YL = Y * 0.9; YU = Y * 1.1
    res = imprecise_dea(XL, XU, YL, YU)
    assert (res["efficiency_low"] <= res["efficiency_high"] + 1e-6).all()


def test_imprecise_point_data_collapses_to_ccr(simple_data):
    """When low = high (point values), interval collapses to CCR."""
    X, Y = simple_data
    res = imprecise_dea(X, X, Y, Y, rts="crs")
    ccr_eff = ccr(X, Y, orientation="input").efficiency
    np.testing.assert_allclose(res["efficiency_low"], ccr_eff, atol=1e-6)
    np.testing.assert_allclose(res["efficiency_high"], ccr_eff, atol=1e-6)


def test_imprecise_low_below_point_high_above(simple_data):
    """Best-case eff <= point eff <= worst-case eff (mostly)."""
    X, Y = simple_data
    XL = X * 0.95; XU = X * 1.05
    YL = Y * 0.95; YU = Y * 1.05
    res = imprecise_dea(XL, XU, YL, YU)
    point = ccr(X, Y, orientation="input").efficiency
    # Some tolerance: best <= point + 0.05, worst >= point - 0.05
    assert (res["efficiency_low"] <= point + 0.05).all()
    assert (res["efficiency_high"] >= point - 0.05).all()


def test_imprecise_invalid_bounds(simple_data):
    X, Y = simple_data
    XL = X.copy(); XU = X * 0.5  # XL > XU - invalid
    with pytest.raises(ValueError, match="bound"):
        imprecise_dea(XL, XU, Y, Y)


# ===================== A11: super-SBM
def test_super_sbm_runs(simple_data):
    X, Y = simple_data
    res = super_sbm(X, Y, orientation="input", rts="crs")
    assert res.efficiency.shape == (5,)
    assert "feasible" in res.extra


def test_super_sbm_efficient_above_one(simple_data):
    """Frontier DMUs in standard SBM should get >= 1 in super-SBM
    when feasible (they were efficient -> super-eff at least 1)."""
    X, Y = simple_data
    sbm_eff = sbm(X, Y, orientation="input", rts="crs").efficiency
    sup = super_sbm(X, Y, orientation="input", rts="crs")
    feasible = sup.extra["feasible"]
    eff_dmus = (sbm_eff >= 0.999) & feasible
    if eff_dmus.any():
        # Super-SBM scores for previously-efficient DMUs should be >= 1
        # within numerical tolerance. (Note: input super-SBM gives values
        # >= 1 for previously-efficient frontier DMUs.)
        assert (sup.efficiency[eff_dmus] >= 1.0 - 1e-3).all()


def test_super_sbm_orientation(simple_data):
    X, Y = simple_data
    inp = super_sbm(X, Y, orientation="input")
    out = super_sbm(X, Y, orientation="output")
    non = super_sbm(X, Y, orientation="non-oriented")
    assert inp.efficiency.shape == out.efficiency.shape == non.efficiency.shape
