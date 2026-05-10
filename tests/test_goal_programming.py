"""Tests for Goal Programming DEA."""
import numpy as np
import pytest

from pydeax import goal_programming_dea, goal_programming_dea_panel


@pytest.fixture
def simple_data():
    X = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 3.0],
                  [4.0, 6.0],
                  [5.0, 5.0]])
    Y = np.array([[2.0], [4.0], [5.0], [4.0], [6.0]])
    return X, Y


# ---------- single-DMU GP-DEA
def test_gp_dea_runs(simple_data):
    X, Y = simple_data
    res = goal_programming_dea(X, Y, target_inputs=[3.0, 3.0],
                                  target_outputs=[5.0])
    assert res["feasible"]
    assert res["achieved_inputs"].shape == (2,)
    assert res["achieved_outputs"].shape == (1,)


def test_gp_dea_target_in_pps_zero_deviation(simple_data):
    """If the target IS one of the existing DMUs, the LP should
    achieve zero penalised deviation by setting lambda on that DMU."""
    X, Y = simple_data
    # DMU 2 has x=(3,3), y=5. Target = exactly DMU 2's values.
    res = goal_programming_dea(X, Y, target_inputs=[3.0, 3.0],
                                  target_outputs=[5.0])
    assert res["total_deviation"] == pytest.approx(0.0, abs=1e-6)
    # All deviations zero
    assert (res["input_overshoot"] < 1e-6).all()
    assert (res["output_undershoot"] < 1e-6).all()


def test_gp_dea_target_too_ambitious(simple_data):
    """Asking for an output level beyond the dataset should produce
    a non-zero output_undershoot under default 'under' penalty."""
    X, Y = simple_data
    res = goal_programming_dea(X, Y, target_inputs=[1.0, 1.0],
                                  target_outputs=[100.0])
    assert res["feasible"]
    assert res["output_undershoot"][0] > 0
    # Achieved output should be < target
    assert res["achieved_outputs"][0] < 100.0


def test_gp_dea_input_overshoot_penalised(simple_data):
    """When input_penalty='over', the LP should avoid achieved_x > target_x.
    With a stretch goal of producing y=6 with very small inputs, some
    overshoot may be needed."""
    X, Y = simple_data
    res = goal_programming_dea(X, Y, target_inputs=[1.0, 1.0],
                                  target_outputs=[6.0],
                                  input_penalty="over",
                                  output_penalty="under")
    assert res["feasible"]
    # Overshoot is non-negative
    assert (res["input_overshoot"] >= -1e-9).all()
    assert (res["input_undershoot"] >= -1e-9).all()


def test_gp_dea_lambda_sums_to_one_under_vrs(simple_data):
    X, Y = simple_data
    res = goal_programming_dea(X, Y, target_inputs=[3.0, 3.0],
                                  target_outputs=[5.0], rts="vrs")
    assert abs(res["lambdas"].sum() - 1.0) < 1e-6


def test_gp_dea_achieved_equals_lambda_X(simple_data):
    X, Y = simple_data
    res = goal_programming_dea(X, Y, target_inputs=[2.0, 3.0],
                                  target_outputs=[3.5])
    np.testing.assert_allclose(res["achieved_inputs"],
                                 res["lambdas"] @ X, atol=1e-6)
    np.testing.assert_allclose(res["achieved_outputs"],
                                 res["lambdas"] @ Y, atol=1e-6)


def test_gp_dea_weights(simple_data):
    """Putting heavy weight on input 0 should favour matching that
    input over input 1."""
    X, Y = simple_data
    target_x = [1.5, 6.0]   # half of DMU 1's input 0, etc.
    target_y = [2.5]
    r_uniform = goal_programming_dea(X, Y, target_x, target_y,
                                       input_penalty="both")
    r_skewed = goal_programming_dea(X, Y, target_x, target_y,
                                      input_penalty="both",
                                      weights_input=[100.0, 1.0])
    # In skewed case, achieved_x[0] should be closer to target than uniform
    err_uniform = abs(r_uniform["achieved_inputs"][0] - target_x[0])
    err_skewed  = abs(r_skewed["achieved_inputs"][0] - target_x[0])
    assert err_skewed <= err_uniform + 1e-6


def test_gp_dea_invalid_penalty(simple_data):
    X, Y = simple_data
    with pytest.raises(ValueError, match="penalty"):
        goal_programming_dea(X, Y, [3.0, 3.0], [5.0],
                                input_penalty="bogus")


def test_gp_dea_wrong_target_shape(simple_data):
    X, Y = simple_data
    with pytest.raises(ValueError, match="length m"):
        goal_programming_dea(X, Y, [3.0], [5.0])  # only 1 input target
    with pytest.raises(ValueError, match="length s"):
        goal_programming_dea(X, Y, [3.0, 3.0], [5.0, 6.0])  # 2 outputs


# ---------- panel
def test_gp_dea_panel_uniform(simple_data):
    X, Y = simple_data
    n = X.shape[0]
    res = goal_programming_dea_panel(X, Y,
                                        target_inputs=[3.0, 3.0],
                                        target_outputs=[5.0])
    assert res["achieved_inputs"].shape == (n, 2)
    assert res["achieved_outputs"].shape == (n, 1)
    assert res["total_deviation"].shape == (n,)
    assert res["feasible"].all()


def test_gp_dea_panel_per_dmu(simple_data):
    X, Y = simple_data
    n = X.shape[0]
    # Per-DMU targets: each DMU's own inputs but ambitious output 7
    Tx = X.copy()
    Ty = np.full((n, 1), 7.0)
    res = goal_programming_dea_panel(X, Y, Tx, Ty)
    assert res["achieved_outputs"].shape == (n, 1)
    # All DMUs need undershoot since 7 exceeds dataset max (6)
    assert (res["output_undershoot"] > 0).all()


def test_gp_dea_panel_wrong_shape(simple_data):
    X, Y = simple_data
    bad = np.zeros((4, 2))   # n=5 expected
    with pytest.raises(ValueError):
        goal_programming_dea_panel(X, Y, bad, [5.0])
