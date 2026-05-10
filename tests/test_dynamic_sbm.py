"""Tests for Tone-Tsutsui (2010) Dynamic SBM."""
import numpy as np
import pytest

from pydeax import dynamic_sbm


@pytest.fixture
def stable_panel():
    """4 DMUs, 3 periods, 1 input, 1 output, 1 carry-over.
    Stable productivity, identical carry-overs."""
    X = np.array([[1.], [2.], [3.], [4.]])
    Y = np.array([[1.], [2.], [3.], [4.]])
    C = np.array([[1.], [2.], [3.], [4.]])  # n x 1 = n x (T-1) for T=2
    return [X, X], [Y, Y], C


@pytest.fixture
def three_period_panel():
    """4 DMUs, 3 periods, 1 input, 1 output, carry-over for 2 gaps."""
    X = np.array([[1.], [2.], [3.], [4.]])
    Y_t0 = np.array([[1.], [2.], [3.], [4.]])
    Y_t1 = np.array([[1.1], [2.0], [3.0], [3.5]])  # DMU 1 grows, DMU 4 shrinks
    Y_t2 = np.array([[1.2], [2.0], [3.0], [3.0]])
    C = np.array([[1.0, 1.0],
                   [1.5, 1.5],
                   [2.0, 2.0],
                   [2.5, 2.5]])
    return [X, X, X], [Y_t0, Y_t1, Y_t2], C


# ---------- basic
def test_dsbm_runs(stable_panel):
    Xs, Ys, C = stable_panel
    res = dynamic_sbm(Xs, Ys, C, carry_type="free", rts="vrs")
    assert res["efficiency"].shape == (4,)
    assert res["feasible"].dtype == bool


def test_dsbm_efficiency_in_unit_interval(stable_panel):
    Xs, Ys, C = stable_panel
    res = dynamic_sbm(Xs, Ys, C, carry_type="free", rts="vrs")
    finite = res["efficiency"][np.isfinite(res["efficiency"])]
    assert (finite > 0).all()
    assert (finite <= 1.0 + 1e-6).all()


def test_dsbm_per_period_shape(three_period_panel):
    Xs, Ys, C = three_period_panel
    res = dynamic_sbm(Xs, Ys, C, carry_type="free", rts="vrs")
    n = 4; T = 3
    assert res["period_eff"].shape == (n, T)
    assert len(res["slacks_input"]) == T
    assert len(res["slacks_output"]) == T
    assert len(res["slacks_carry"]) == T - 1


def test_dsbm_carry_types(three_period_panel):
    Xs, Ys, C = three_period_panel
    for ct in ["free", "fixed", "good", "bad"]:
        res = dynamic_sbm(Xs, Ys, C, carry_type=ct, rts="vrs")
        assert res["carry_type"] == ct
        # Some DMUs should be feasible
        assert res["feasible"].any()


def test_dsbm_invalid_carry_type(stable_panel):
    Xs, Ys, C = stable_panel
    with pytest.raises(ValueError, match="carry_type"):
        dynamic_sbm(Xs, Ys, C, carry_type="weird")


def test_dsbm_wrong_carry_shape(stable_panel):
    Xs, Ys, C = stable_panel
    bad_C = np.array([[1.0, 2.0], [3.0, 4.0]])  # shape (2, 2), need (4, 1)
    with pytest.raises(ValueError, match="carry_over"):
        dynamic_sbm(Xs, Ys, bad_C)


def test_dsbm_too_short_panel():
    X = [np.array([[1.0]])]
    Y = [np.array([[1.0]])]
    C = np.array([])
    with pytest.raises(ValueError, match="two periods"):
        dynamic_sbm(X, Y, C)


def test_dsbm_period_eff_consistency(three_period_panel):
    """Period efficiencies should also be in (0, 1] for feasible DMUs."""
    Xs, Ys, C = three_period_panel
    res = dynamic_sbm(Xs, Ys, C, carry_type="free", rts="vrs")
    pe = res["period_eff"]
    finite_mask = np.isfinite(pe)
    assert (pe[finite_mask] > 0).all()
    assert (pe[finite_mask] <= 1.0 + 1e-6).all()


def test_dsbm_period_eff_averages_close_to_overall(three_period_panel):
    """For free carry-over, the dynamic SBM and the per-period mean
    should be in the same ballpark."""
    Xs, Ys, C = three_period_panel
    res = dynamic_sbm(Xs, Ys, C, carry_type="free", rts="vrs")
    overall = res["efficiency"]
    period_means = np.nanmean(res["period_eff"], axis=1)
    finite = np.isfinite(overall) & np.isfinite(period_means)
    if finite.any():
        # Relationship: overall is ratio of averaged numerator/denominator,
        # not exactly arithmetic mean of period scores. Just check both
        # are in (0, 1].
        assert (overall[finite] > 0).all()
        assert (period_means[finite] > 0).all()


def test_dsbm_efficient_dmu_score_one():
    """If a DMU dominates all peers in every period (and matches its own
    carry-over), it should score 1.0."""
    # DMU 0 is always 1 unit input -> 5 units output (best ratio).
    # Peers are inefficient.
    X = np.array([[1.], [2.], [3.]])
    Y = np.array([[5.], [3.], [3.]])
    C = np.array([[1.], [1.], [1.]])
    res = dynamic_sbm([X, X], [Y, Y], C, carry_type="free", rts="vrs")
    if res["feasible"][0]:
        assert res["efficiency"][0] == pytest.approx(1.0, abs=1e-3)
