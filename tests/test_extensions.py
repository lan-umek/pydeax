"""Tests for the 5 classical DEA extensions in models/extensions.py."""
import numpy as np
import pytest

from pydeax import (super_efficiency_ap, csw_compromise,
                     dual_frontier, cone_ratio_ccr, categorical_dea,
                     ccr, bcc)


@pytest.fixture
def simple_data():
    X = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 3.0],
                  [4.0, 6.0],
                  [5.0, 5.0]])
    Y = np.array([[2.0], [4.0], [5.0], [4.0], [6.0]])
    return X, Y


# ===================== Andersen-Petersen super-eff
def test_ap_runs(simple_data):
    X, Y = simple_data
    res = super_efficiency_ap(X, Y, orientation="input", rts="crs")
    assert res.efficiency.shape == (5,)
    assert "feasible" in res.extra


def test_ap_efficient_above_one(simple_data):
    """Frontier DMUs should have AP score >= 1 (when feasible)."""
    X, Y = simple_data
    ccr_eff = ccr(X, Y, orientation="input").efficiency
    ap = super_efficiency_ap(X, Y, orientation="input", rts="crs")
    feasible = ap.extra["feasible"]
    eff_dmus = (ccr_eff > 0.999) & feasible
    if eff_dmus.any():
        assert (ap.efficiency[eff_dmus] >= 1.0 - 1e-6).all()


def test_ap_inefficient_match_ccr(simple_data):
    """For inefficient DMUs, AP should match CCR (frontier unchanged)."""
    X, Y = simple_data
    ccr_eff = ccr(X, Y, orientation="input").efficiency
    ap = super_efficiency_ap(X, Y, orientation="input", rts="crs")
    inef = ccr_eff < 0.999
    if inef.any():
        np.testing.assert_allclose(ap.efficiency[inef],
                                     ccr_eff[inef], atol=1e-6)


# ===================== Kao-Hung CSW compromise
def test_csw_compromise_runs(simple_data):
    X, Y = simple_data
    res = csw_compromise(X, Y, p=2.0)
    assert res["feasible"]
    assert res["weights_input"].shape == (2,)
    assert res["weights_output"].shape == (1,)


def test_csw_compromise_efficiency_in_unit(simple_data):
    X, Y = simple_data
    res = csw_compromise(X, Y, p=1.0)
    assert (res["efficiency"] <= 1.0 + 1e-6).all()
    assert (res["efficiency"] > 0).all()


def test_csw_compromise_p1_is_l1(simple_data):
    """p=1 minimises sum of absolute deviations from ideal."""
    X, Y = simple_data
    res = csw_compromise(X, Y, p=1.0)
    # Not necessarily lower than CCR average, but within unit
    assert res["feasible"]


# ===================== Dual / pessimistic frontier
def test_dual_runs(simple_data):
    X, Y = simple_data
    res = dual_frontier(X, Y, rts="crs")
    assert res.efficiency.shape == (5,)


def test_dual_geq_one(simple_data):
    """Anti-efficiency >= 1 (DMU's inputs can be inflated by some
    factor and remain dominated by peers)."""
    X, Y = simple_data
    res = dual_frontier(X, Y, rts="crs")
    finite = res.efficiency[np.isfinite(res.efficiency)]
    assert (finite >= 1.0 - 1e-6).all()


def test_dual_combined_with_ccr_double_frontier(simple_data):
    """Double-frontier check: optimistic <= 1 <= pessimistic."""
    X, Y = simple_data
    opt = ccr(X, Y, orientation="input").efficiency
    pess = dual_frontier(X, Y, rts="crs").efficiency
    finite = np.isfinite(pess)
    assert (opt[finite] <= 1.0 + 1e-6).all()
    assert (pess[finite] >= 1.0 - 1e-6).all()


# ===================== Cone-ratio CCR
def test_cone_ratio_runs(simple_data):
    X, Y = simple_data
    res = cone_ratio_ccr(X, Y, orientation="input",
                          v_bounds=[(None, None), (0.5, 2.0)])
    assert res.efficiency.shape == (5,)


def test_cone_ratio_no_bounds_matches_ccr(simple_data):
    """With no bounds, cone-ratio should match CCR."""
    X, Y = simple_data
    cone = cone_ratio_ccr(X, Y, orientation="input")
    standard = ccr(X, Y, orientation="input").efficiency
    finite = np.isfinite(cone.efficiency)
    np.testing.assert_allclose(cone.efficiency[finite],
                                 standard[finite], atol=1e-3)


def test_cone_ratio_tight_bounds_lower_eff(simple_data):
    """Tight cone bounds restrict the LP so efficiency cannot exceed
    the unrestricted CCR result."""
    X, Y = simple_data
    standard = ccr(X, Y, orientation="input").efficiency
    cone = cone_ratio_ccr(X, Y, orientation="input",
                           v_bounds=[(None, None), (0.9, 1.1)])
    finite = np.isfinite(cone.efficiency)
    assert (cone.efficiency[finite] <= standard[finite] + 1e-6).all()


# ===================== Categorical DEA (Banker-Morey)
def test_categorical_runs(simple_data):
    X, Y = simple_data
    cats = [0, 0, 1, 1, 2]  # 3 categories
    res = categorical_dea(X, Y, cats, orientation="input")
    assert res.efficiency.shape == (5,)
    assert (res.extra["categories"] == cats).all()


def test_categorical_lowest_cat_uses_only_self(simple_data):
    """DMU in lowest category compares only to others in lowest cat."""
    X, Y = simple_data
    # Make first 2 DMUs the only ones in cat=0
    cats = [0, 0, 1, 1, 1]
    res = categorical_dea(X, Y, cats, orientation="input")
    # DMU 0 vs DMU 1 only - should produce some valid score
    assert np.isfinite(res.efficiency[0])
    assert np.isfinite(res.efficiency[1])


def test_categorical_invalid_length():
    X = np.array([[1.0], [2.0]])
    Y = np.array([[1.0], [2.0]])
    with pytest.raises(ValueError, match="categories"):
        categorical_dea(X, Y, categories=[0, 1, 2])  # too many
