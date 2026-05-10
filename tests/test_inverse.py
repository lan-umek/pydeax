"""Tests for inverse DEA."""
import numpy as np
import pytest

from pydeax import (inverse_input_change, inverse_output_change,
                     inverse_target_outputs, bcc, ccr)


@pytest.fixture
def simple_data():
    """5 DMUs, 2 inputs, 1 output, BCC frontier."""
    X = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 3.0],
                  [4.0, 6.0],
                  [5.0, 5.0]])
    Y = np.array([[2.0], [4.0], [5.0], [4.0], [6.0]])
    return X, Y


# ---------- inverse_input_change
def test_inverse_input_change_zero_delta(simple_data):
    """If we ask for zero output change, optimum delta_x should be ~0
    for an efficient DMU (the DMU itself satisfies all constraints).
    """
    X, Y = simple_data
    res = inverse_input_change(X, Y, dmu_index=2,  # DMU 2 likely on frontier
                                  delta_outputs=[0.0], rts="vrs")
    assert res["feasible"]
    np.testing.assert_allclose(res["delta_inputs"], 0.0, atol=1e-6)


def test_inverse_input_change_positive_delta_y(simple_data):
    """Asking for output growth should require non-negative input growth."""
    X, Y = simple_data
    res = inverse_input_change(X, Y, dmu_index=0,
                                  delta_outputs=[1.0], rts="vrs")
    assert res["feasible"]
    assert (res["delta_inputs"] >= -1e-9).all()


def test_inverse_input_change_monotonic_in_delta_y(simple_data):
    """Larger output target -> sum of input increases is monotone (non-strict)."""
    X, Y = simple_data
    r1 = inverse_input_change(X, Y, dmu_index=0,
                                 delta_outputs=[1.0], rts="vrs")
    r2 = inverse_input_change(X, Y, dmu_index=0,
                                 delta_outputs=[2.0], rts="vrs")
    s1 = r1["delta_inputs"].sum()
    s2 = r2["delta_inputs"].sum()
    assert s2 >= s1 - 1e-6


def test_inverse_input_change_weights(simple_data):
    """When weight on input 1 is much higher, the LP should prefer to
    grow input 0 and avoid growing input 1 if possible."""
    X, Y = simple_data
    r_uniform = inverse_input_change(X, Y, dmu_index=0,
                                        delta_outputs=[3.0], rts="vrs")
    r_skewed = inverse_input_change(X, Y, dmu_index=0,
                                       delta_outputs=[3.0], rts="vrs",
                                       weights=[1.0, 100.0])
    # In the skewed case input 1 is heavily penalised, so its delta
    # should be <= uniform-case delta on input 1 (or both zero).
    assert r_skewed["delta_inputs"][1] <= r_uniform["delta_inputs"][1] + 1e-6


def test_inverse_input_change_target_efficiency(simple_data):
    """Lower target efficiency means the DMU is allowed to be more
    wasteful, so the LP requires MORE input growth (the constraint
    Sum lambda x <= theta(x+dx) is looser as theta -> 0, but the
    REQUIRED dx grows because x_o + dx must be >= the frontier-implied
    input divided by theta)."""
    X, Y = simple_data
    high = inverse_input_change(X, Y, dmu_index=0,
                                   delta_outputs=[3.0], rts="crs",
                                   target_efficiency=1.0)
    low  = inverse_input_change(X, Y, dmu_index=0,
                                   delta_outputs=[3.0], rts="crs",
                                   target_efficiency=0.5)
    assert high["feasible"] and low["feasible"]
    # higher theta -> closer to the frontier -> less wasted input
    assert high["delta_inputs"].sum() <= low["delta_inputs"].sum() + 1e-6


# ---------- inverse_output_change
def test_inverse_output_change_zero_delta_x(simple_data):
    """No input change -> output change cannot be positive for an
    efficient DMU (it's already on the frontier)."""
    X, Y = simple_data
    res = inverse_output_change(X, Y, dmu_index=2,
                                   delta_inputs=[0.0, 0.0], rts="vrs")
    assert res["feasible"]
    np.testing.assert_allclose(res["delta_outputs"], 0.0, atol=1e-6)


def test_inverse_output_change_positive_delta_x(simple_data):
    """If we add inputs, achievable output increase should be non-negative."""
    X, Y = simple_data
    res = inverse_output_change(X, Y, dmu_index=0,
                                   delta_inputs=[1.0, 1.0], rts="vrs")
    assert res["feasible"]
    assert (res["delta_outputs"] >= -1e-9).all()


def test_inverse_output_change_monotonic_in_delta_x(simple_data):
    """Larger input change -> larger achievable output change (or equal)."""
    X, Y = simple_data
    r_small = inverse_output_change(X, Y, dmu_index=0,
                                       delta_inputs=[0.5, 0.5], rts="vrs")
    r_big   = inverse_output_change(X, Y, dmu_index=0,
                                       delta_inputs=[2.0, 2.0], rts="vrs")
    assert r_big["delta_outputs"].sum() >= r_small["delta_outputs"].sum() - 1e-6


# ---------- inverse_target_outputs (absolute target)
def test_inverse_target_outputs(simple_data):
    """Match the absolute output target rather than delta."""
    X, Y = simple_data
    # DMU 0 currently produces y=2; ask it to produce y=5
    res = inverse_target_outputs(X, Y, dmu_index=0,
                                    target_outputs=[5.0], rts="vrs")
    assert res["feasible"]
    # The feasibility constraint requires output >= y_o + delta = 5
    assert res["new_outputs"][0] == pytest.approx(5.0)


def test_inverse_target_below_current(simple_data):
    """Setting a target below current output is feasible (lambdas can
    just dominate the lower target)."""
    X, Y = simple_data
    # DMU 4 currently produces y=6; ask for y=3 (lower)
    res = inverse_target_outputs(X, Y, dmu_index=4,
                                    target_outputs=[3.0], rts="vrs")
    assert res["feasible"]


# ---------- error handling
def test_invalid_dmu_index(simple_data):
    X, Y = simple_data
    with pytest.raises(IndexError):
        inverse_input_change(X, Y, dmu_index=99, delta_outputs=[0.0])


def test_wrong_delta_shape(simple_data):
    X, Y = simple_data
    with pytest.raises(ValueError, match="length s"):
        inverse_input_change(X, Y, dmu_index=0,
                                delta_outputs=[1.0, 2.0])  # only 1 output
    with pytest.raises(ValueError, match="length m"):
        inverse_output_change(X, Y, dmu_index=0,
                                 delta_inputs=[1.0])       # need 2


def test_wrong_weights_shape(simple_data):
    X, Y = simple_data
    with pytest.raises(ValueError, match="weights"):
        inverse_input_change(X, Y, dmu_index=0,
                                delta_outputs=[0.5],
                                weights=[1.0])  # need 2 input weights
