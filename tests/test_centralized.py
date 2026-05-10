"""Tests for Lozano-Villa centralized resource allocation."""
import numpy as np
import pytest

from pydeax import centralized_input, centralized_output, bcc, ccr


@pytest.fixture
def simple_data():
    """5 DMUs, 2 inputs, 1 output - mix of efficient and inefficient."""
    X = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 3.0],
                  [4.0, 6.0],
                  [5.0, 5.0]])
    Y = np.array([[2.0], [4.0], [5.0], [4.0], [6.0]])
    return X, Y


@pytest.fixture
def all_efficient_data():
    """All DMUs already on the frontier - centralized model should not
    be able to improve anything."""
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    Y = np.array([[1.0], [2.0], [3.0], [4.0]])
    return X, Y


# ---------- input-oriented basics
def test_centralized_input_runs(simple_data):
    X, Y = simple_data
    res = centralized_input(X, Y, rts="vrs")
    assert res["feasible"]
    # Theta should be in (0, 1]
    assert 0 < res["theta_central"] <= 1.0 + 1e-6


def test_centralized_input_preserves_aggregate_output(simple_data):
    X, Y = simple_data
    res = centralized_input(X, Y, rts="vrs")
    np.testing.assert_array_less(
        res["agg_output_before"] - res["agg_output_after"], 1e-6)


def test_centralized_input_at_least_as_good_as_individual(simple_data):
    """Theta_central <= 1, often <= mean individual efficiency.
    Centralized planner cannot do worse than leaving each DMU alone."""
    X, Y = simple_data
    res = centralized_input(X, Y, rts="vrs")
    # Centralized model can reallocate, so theta_central should be
    # less than or equal to 1
    assert res["theta_central"] <= 1.0 + 1e-6


def test_centralized_input_savings_pct(simple_data):
    X, Y = simple_data
    res = centralized_input(X, Y, rts="vrs")
    expected = 100.0 * (1.0 - res["theta_central"])
    assert abs(res["input_savings_pct"] - expected) < 1e-9


def test_centralized_input_efficient_data(all_efficient_data):
    """When every DMU is already efficient, theta_central = 1."""
    X, Y = all_efficient_data
    res = centralized_input(X, Y, rts="crs")
    assert abs(res["theta_central"] - 1.0) < 1e-6


def test_centralized_input_lambda_shape(simple_data):
    X, Y = simple_data
    n = X.shape[0]
    res = centralized_input(X, Y, rts="vrs")
    assert res["lambdas"].shape == (n, n)
    # Lambdas non-negative
    assert (res["lambdas"] >= -1e-9).all()


def test_centralized_input_vrs_lambda_sum(simple_data):
    X, Y = simple_data
    n = X.shape[0]
    res = centralized_input(X, Y, rts="vrs")
    # Each row of Lambda sums to 1 under VRS
    for j in range(n):
        assert abs(res["lambdas"][j].sum() - 1.0) < 1e-6


def test_centralized_input_crs_lambda(simple_data):
    X, Y = simple_data
    n = X.shape[0]
    res = centralized_input(X, Y, rts="crs")
    # Under CRS, lambda rows are unconstrained -> may not sum to 1
    assert res["lambdas"].shape == (n, n)


def test_centralized_input_crs_at_least_as_aggressive_as_vrs(simple_data):
    """CRS gives more reallocation freedom -> equal or smaller theta."""
    X, Y = simple_data
    crs = centralized_input(X, Y, rts="crs")
    vrs = centralized_input(X, Y, rts="vrs")
    assert crs["theta_central"] <= vrs["theta_central"] + 1e-6


# ---------- output-oriented basics
def test_centralized_output_runs(simple_data):
    X, Y = simple_data
    res = centralized_output(X, Y, rts="vrs")
    assert res["feasible"]
    # Phi should be >= 1
    assert res["phi_central"] >= 1.0 - 1e-6


def test_centralized_output_preserves_aggregate_input(simple_data):
    X, Y = simple_data
    res = centralized_output(X, Y, rts="vrs")
    np.testing.assert_array_less(
        res["agg_input_after"] - res["agg_input_before"], 1e-6)


def test_centralized_output_growth_pct(simple_data):
    X, Y = simple_data
    res = centralized_output(X, Y, rts="vrs")
    expected = 100.0 * (res["phi_central"] - 1.0)
    assert abs(res["output_growth_pct"] - expected) < 1e-9


def test_centralized_output_efficient_data(all_efficient_data):
    """All efficient data -> phi = 1 (no growth possible)."""
    X, Y = all_efficient_data
    res = centralized_output(X, Y, rts="crs")
    assert abs(res["phi_central"] - 1.0) < 1e-6


def test_centralized_output_crs_at_least_as_aggressive_as_vrs(simple_data):
    """CRS gives more reallocation freedom -> equal or larger phi."""
    X, Y = simple_data
    crs = centralized_output(X, Y, rts="crs")
    vrs = centralized_output(X, Y, rts="vrs")
    assert crs["phi_central"] >= vrs["phi_central"] - 1e-6


# ---------- consistency
def test_new_xy_match_lambda_X(simple_data):
    """Verify X' = Lambda X, Y' = Lambda Y."""
    X, Y = simple_data
    res = centralized_input(X, Y, rts="vrs")
    np.testing.assert_allclose(res["new_inputs"], res["lambdas"] @ X, atol=1e-6)
    np.testing.assert_allclose(res["new_outputs"], res["lambdas"] @ Y, atol=1e-6)


def test_invalid_rts_raises(simple_data):
    X, Y = simple_data
    with pytest.raises(ValueError, match="RTS"):
        centralized_input(X, Y, rts="bogus")


def test_shape_mismatch_raises():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    Y = np.array([[1.0]])  # 1 row but X has 2
    with pytest.raises(ValueError):
        centralized_input(X, Y)
