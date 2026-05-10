"""Tests for Common Set of Weights (CSW) models."""
import numpy as np
import pytest

from pydeax import csw_aggregate, csw_max_min, ccr


@pytest.fixture
def simple_data():
    X = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 3.0],
                  [4.0, 6.0],
                  [5.0, 5.0]])
    Y = np.array([[2.0], [4.0], [5.0], [4.0], [6.0]])
    return X, Y


# ---------- aggregate CSW
def test_csw_aggregate_runs(simple_data):
    X, Y = simple_data
    res = csw_aggregate(X, Y)
    assert res["feasible"]
    assert res["weights_input"].shape == (2,)
    assert res["weights_output"].shape == (1,)
    assert res["efficiency"].shape == (5,)


def test_csw_aggregate_efficiency_at_most_one(simple_data):
    X, Y = simple_data
    res = csw_aggregate(X, Y)
    assert (res["efficiency"] <= 1.0 + 1e-6).all()


def test_csw_aggregate_at_most_individual_ccr(simple_data):
    """CSW efficiency cannot exceed individual CCR efficiency
    (CCR is the upper envelope under DMU-specific weights)."""
    X, Y = simple_data
    csw = csw_aggregate(X, Y)["efficiency"]
    ccr_eff = ccr(X, Y, orientation="input").efficiency
    assert (csw <= ccr_eff + 1e-6).all()


def test_csw_aggregate_weights_positive(simple_data):
    X, Y = simple_data
    eps = 1e-6
    res = csw_aggregate(X, Y, eps=eps)
    assert (res["weights_input"] >= eps - 1e-9).all()
    assert (res["weights_output"] >= eps - 1e-9).all()


def test_csw_aggregate_objective_matches_aggregate_efficiency(simple_data):
    """The LP objective equals (u . sum_y) which under the normalisation
    sum_v . sum_x = 1 is exactly the aggregate-DMU efficiency."""
    X, Y = simple_data
    res = csw_aggregate(X, Y)
    agg_x = X.sum(axis=0); agg_y = Y.sum(axis=0)
    eff_agg = (agg_y @ res["weights_output"]) / (agg_x @ res["weights_input"])
    assert abs(eff_agg - res["agg_efficiency"]) < 1e-6


def test_csw_aggregate_rank_array(simple_data):
    X, Y = simple_data
    res = csw_aggregate(X, Y)
    # Ranks are 1..n, no duplicates (for distinct efficiencies, generally true)
    n = len(res["efficiency"])
    assert set(res["rank"]).issubset(set(range(1, n + 1)))


# ---------- maxmin CSW
def test_csw_max_min_runs(simple_data):
    X, Y = simple_data
    res = csw_max_min(X, Y, tol=1e-3)
    assert res["feasible"]
    assert res["weights_input"].shape == (2,)
    assert res["weights_output"].shape == (1,)
    assert 0 <= res["min_efficiency"] <= 1.0 + 1e-6


def test_csw_max_min_efficiency_at_most_one(simple_data):
    X, Y = simple_data
    res = csw_max_min(X, Y, tol=1e-3)
    assert (res["efficiency"] <= 1.0 + 1e-6).all()


def test_csw_max_min_min_at_least_aggregate_min(simple_data):
    """Maxmin CSW maximises the minimum efficiency, so its min should
    be >= the aggregate CSW's min (within numerical tolerance)."""
    X, Y = simple_data
    agg = csw_aggregate(X, Y)
    mm = csw_max_min(X, Y, tol=1e-4)
    assert mm["min_efficiency"] >= agg["efficiency"].min() - 1e-3


def test_csw_max_min_alpha_matches_min(simple_data):
    """The alpha returned should equal the minimum efficiency
    (within tolerance)."""
    X, Y = simple_data
    res = csw_max_min(X, Y, tol=1e-5, max_iter=80)
    assert abs(res["alpha"] - res["min_efficiency"]) < 1e-3


# ---------- shape / errors
def test_shape_mismatch_raises():
    X = np.array([[1.0, 2.0]])
    Y = np.array([[1.0], [2.0]])
    with pytest.raises(ValueError):
        csw_aggregate(X, Y)
