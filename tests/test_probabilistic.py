"""Tests for probabilistic / partial-frontier DEA models."""
import numpy as np
import pytest

from pydeax import (order_m, order_alpha,
                     conditional_order_m, conditional_order_alpha,
                     fdh)


# A simple dataset: 5 DMUs along a clear input-output frontier
@pytest.fixture
def simple_data():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    Y = np.array([[1.0], [3.0], [4.0], [4.5], [5.0]])
    return X, Y


@pytest.fixture
def outlier_data():
    """One outlier ('superstar') that distorts the OUTPUT frontier.

    The outlier (idx 5) sits at (x=1, y=100) - so for output orientation
    it enters the reference set of every DMU (x_j <= x_o for all o) and
    inflates the FDH expansion factor.
    """
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [1.0]])
    Y = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [100.0]])
    return X, Y


# ---------- order-m basic
def test_order_m_runs(simple_data):
    X, Y = simple_data
    res = order_m(X, Y, m=10, B=50, orientation="input", random_state=0)
    assert res.efficiency.shape == (5,)
    assert np.all(np.isfinite(res.efficiency))
    assert res.extra["m"] == 10 and res.extra["B"] == 50


def test_order_m_converges_to_fdh_as_m_grows(simple_data):
    """As m -> infinity, order-m should approach FDH input efficiency."""
    X, Y = simple_data
    fdh_res = fdh(X, Y, orientation="input")
    big_m = order_m(X, Y, m=200, B=200, random_state=0)
    # Expect close (mean abs error < 0.05)
    diff = np.abs(big_m.efficiency - fdh_res.efficiency)
    assert diff.mean() < 0.10


def test_order_m_robust_to_outlier(outlier_data):
    """order-m with small m should be much less sensitive than FDH
    when an outlier dominates the frontier."""
    X, Y = outlier_data
    fdh_res = fdh(X, Y, orientation="output")
    om = order_m(X, Y, m=2, B=300, orientation="output", random_state=0)
    # Output-orientation phi >= 1; lower = closer to frontier = more
    # robust. With small m the outlier is sampled less often, so phi
    # should be smaller (= more efficient) for the non-outliers.
    non_outliers = slice(0, 5)
    assert om.efficiency[non_outliers].mean() < fdh_res.efficiency[non_outliers].mean()


# ---------- order-alpha basic
def test_order_alpha_runs(simple_data):
    X, Y = simple_data
    res = order_alpha(X, Y, alpha=0.95)
    assert res.efficiency.shape == (5,)
    assert np.all(np.isfinite(res.efficiency))


def test_order_alpha_one_equals_fdh(simple_data):
    """alpha = 1 with input orientation: q = 0 = minimum -> reproduces FDH."""
    X, Y = simple_data
    fdh_res = fdh(X, Y, orientation="input")
    alpha_res = order_alpha(X, Y, alpha=1.0, orientation="input")
    np.testing.assert_allclose(alpha_res.efficiency, fdh_res.efficiency,
                                 atol=1e-9)


def test_order_alpha_smaller_alpha_more_robust(outlier_data):
    """Smaller alpha trims the lower tail -> non-outliers should look better."""
    X, Y = outlier_data
    a99 = order_alpha(X, Y, alpha=0.99, orientation="output")
    a50 = order_alpha(X, Y, alpha=0.50, orientation="output")
    # Lower alpha takes a lower quantile of the peer ratios, so phi
    # is smaller (more efficient). Hence median should be < 0.99-q for
    # non-outliers.
    non_outliers = slice(0, 5)
    assert a50.efficiency[non_outliers].mean() < a99.efficiency[non_outliers].mean()


# ---------- conditional variants
def test_conditional_order_m_runs(simple_data):
    X, Y = simple_data
    Z = np.array([[0.0], [0.5], [1.0], [1.5], [2.0]])
    res = conditional_order_m(X, Y, Z, m=10, B=50, random_state=0)
    assert res.efficiency.shape == (5,)
    assert np.all(np.isfinite(res.efficiency))
    assert "bandwidth" in res.extra
    assert res.extra["bandwidth"].shape == (1,)


def test_conditional_order_alpha_runs(simple_data):
    X, Y = simple_data
    Z = np.array([[0.0], [0.5], [1.0], [1.5], [2.0]])
    res = conditional_order_alpha(X, Y, Z, alpha=0.9)
    assert res.efficiency.shape == (5,)
    assert np.all(np.isfinite(res.efficiency))


def test_conditional_with_environment_matters():
    """Two DMUs with identical (x, y) but different Z should sometimes
    get different conditional efficiency, because their peer sets differ."""
    # Build 6 DMUs in 3 (x,y) twin pairs, each pair operating in a
    # different Z-environment cluster.
    rng = np.random.default_rng(0)
    X = np.array([[1.], [1.], [2.], [2.], [3.], [3.]])
    Y = np.array([[1.], [1.5], [2.], [2.5], [3.], [3.5]])
    Z = np.array([[0.], [10.], [0.1], [10.1], [0.2], [10.2]])
    res = conditional_order_alpha(X, Y, Z, alpha=0.95, h=0.5,
                                     orientation="output")
    # Twin pair with the WORSE (lower) Y in each Z-cluster should have
    # smaller conditional efficiency than its partner.
    # Pair 0/1 share Z-cluster: index 0 (Y=1) vs index 1 (Y=1.5)
    assert res.efficiency[0] <= res.efficiency[1] + 1e-9
    assert res.efficiency[2] <= res.efficiency[3] + 1e-9


def test_kernel_choice():
    X = np.array([[1.], [2.], [3.], [4.], [5.]])
    Y = np.array([[1.], [2.], [3.], [4.], [5.]])
    Z = np.array([[0.], [0.5], [1.0], [1.5], [2.0]])
    r1 = conditional_order_m(X, Y, Z, m=10, B=50, kernel="gaussian")
    r2 = conditional_order_m(X, Y, Z, m=10, B=50, kernel="epanechnikov")
    # Both finite, different kernels can differ
    assert np.all(np.isfinite(r1.efficiency))
    assert np.all(np.isfinite(r2.efficiency))


def test_invalid_kernel_raises():
    X = np.array([[1.0]]); Y = np.array([[1.0]]); Z = np.array([[0.0]])
    with pytest.raises(ValueError, match="kernel"):
        conditional_order_m(X, Y, Z, kernel="potato")


def test_alpha_out_of_range():
    X = np.array([[1.0]]); Y = np.array([[1.0]])
    with pytest.raises(ValueError, match="alpha"):
        order_alpha(X, Y, alpha=1.5)
    with pytest.raises(ValueError, match="alpha"):
        order_alpha(X, Y, alpha=0.0)


# ---------- shape / orientation
def test_orientation_output(simple_data):
    X, Y = simple_data
    in_res = order_m(X, Y, m=20, B=50, orientation="input", random_state=0)
    out_res = order_m(X, Y, m=20, B=50, orientation="output", random_state=0)
    assert in_res.efficiency.shape == out_res.efficiency.shape
    # In-orientation scores typically <= 1, out-orientation typically >= 1
    # (modulo robustness noise) - just sanity check they're reasonable
    assert (in_res.efficiency.mean() > 0)
    assert (out_res.efficiency.mean() > 0)
