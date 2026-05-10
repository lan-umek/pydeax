"""Tests for DEA models that handle negative inputs/outputs."""
import numpy as np
import pytest

from pydeax import rdm, modified_sbm, ccr, bcc


# A small dataset where one DMU has a negative output
# (think: profit). 5 DMUs, 1 input, 1 output.
@pytest.fixture
def neg_data():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    Y = np.array([[2.0], [4.0], [6.0], [3.0], [-1.0]])
    return X, Y


# A purely positive dataset for sanity checks
@pytest.fixture
def pos_data():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    Y = np.array([[2.0], [4.0], [5.0], [3.0]])
    return X, Y


# ---------- RDM
def test_rdm_runs_with_negatives(neg_data):
    X, Y = neg_data
    res = rdm(X, Y, rts="vrs")
    assert res.efficiency.shape == (5,)
    assert np.all(np.isfinite(res.efficiency))
    # Efficiency in [0, 1]
    assert np.all((res.efficiency >= -1e-9) & (res.efficiency <= 1 + 1e-9))


def test_rdm_frontier_dmus_get_one(neg_data):
    X, Y = neg_data
    res = rdm(X, Y, rts="vrs")
    # The two extreme productive DMUs (smallest x with largest y for given range
    # or largest y) sit on the frontier and should hit beta=0 -> eff=1.
    assert max(res.efficiency) == pytest.approx(1.0, abs=1e-6)


def test_rdm_negative_output_dmu_gets_low_score(neg_data):
    X, Y = neg_data
    res = rdm(X, Y, rts="vrs")
    # DMU 4 has biggest input (5) and a negative output (-1) -> definitely
    # not on the frontier.
    assert res.efficiency[4] < 1.0


def test_rdm_extra_beta_recorded(neg_data):
    X, Y = neg_data
    res = rdm(X, Y, rts="vrs")
    assert "beta" in res.extra
    assert res.extra["beta"].shape == (5,)
    # beta = 1 - efficiency
    np.testing.assert_allclose(res.extra["beta"], 1.0 - res.efficiency, atol=1e-6)


def test_rdm_crs_and_vrs_differ(neg_data):
    X, Y = neg_data
    res_crs = rdm(X, Y, rts="crs")
    res_vrs = rdm(X, Y, rts="vrs")
    # CRS frontier is tighter -> CRS efficiency <= VRS efficiency
    assert np.all(res_crs.efficiency <= res_vrs.efficiency + 1e-6)


# ---------- Modified SBM
def test_modified_sbm_runs_with_negatives(neg_data):
    X, Y = neg_data
    res = modified_sbm(X, Y, rts="vrs")
    assert res.efficiency.shape == (5,)
    finite = res.efficiency[np.isfinite(res.efficiency)]
    assert len(finite) == 5
    # In (0, 1]
    assert np.all((finite > -1e-9) & (finite <= 1 + 1e-6))


def test_modified_sbm_frontier_dmus(neg_data):
    X, Y = neg_data
    res = modified_sbm(X, Y, rts="vrs")
    # At least one DMU on the frontier
    assert max(res.efficiency) == pytest.approx(1.0, abs=1e-3)


def test_modified_sbm_orientation(neg_data):
    X, Y = neg_data
    out_no  = modified_sbm(X, Y, orientation="non-oriented")
    out_in  = modified_sbm(X, Y, orientation="input")
    out_out = modified_sbm(X, Y, orientation="output")
    # All 3 orientations return finite scores
    for r in (out_no, out_in, out_out):
        assert np.all(np.isfinite(r.efficiency))


# ---------- Sanity: classical CCR errors on negatives
def test_classical_ccr_rejects_negatives(neg_data):
    X, Y = neg_data
    with pytest.raises(ValueError, match="Negative"):
        ccr(X, Y)


# ---------- Cross-check: on purely positive data, RDM gives sensible results
def test_rdm_on_positive_data(pos_data):
    X, Y = pos_data
    res = rdm(X, Y, rts="vrs")
    # All scores in [0, 1], at least one is on the frontier
    assert np.all((res.efficiency >= -1e-9) & (res.efficiency <= 1 + 1e-6))
    assert max(res.efficiency) == pytest.approx(1.0, abs=1e-6)


def test_modified_sbm_on_positive_data(pos_data):
    X, Y = pos_data
    res = modified_sbm(X, Y, rts="vrs")
    assert np.all(np.isfinite(res.efficiency))
    assert max(res.efficiency) == pytest.approx(1.0, abs=1e-3)
