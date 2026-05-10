"""Numerical-stability benchmark on pathological datasets.

Each test exercises a class of inputs that historically trips up DEA
implementations: extreme scale ratios, collinear or constant columns,
tied DMUs, degenerate dimensions, very large n, etc. The point is not
to verify a particular numeric value but to assert two robustness
contracts:

1. The library must not crash with NaN / Inf / unhandled exception
   on a pathological-but-legal input.
2. Either it returns finite scores satisfying the basic invariants
   (e.g. CCR-input theta in (0, 1+eps]) **or** it raises a specific,
   documented error.

These tests act as a regression net against silent breakage when the
underlying LP solver, formulation, or solver tolerances change.
"""
from __future__ import annotations
import numpy as np
import pytest
import warnings

import pydeax


# ---------- helpers
def _is_finite_in_unit_interval(eff, *, eps_lo=-1e-6, eps_hi=1.0 + 1e-3):
    """Check input-oriented theta in [0, 1] within tolerance."""
    eff = np.asarray(eff)
    finite = eff[np.isfinite(eff)]
    return np.all(finite >= eps_lo) and np.all(finite <= eps_hi)


def _safe_run(model_fn, X, Y, **kw):
    """Run a model, swallowing scipy/pulp deprecation warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model_fn(X, Y, **kw)


# ============================================================
# 1. Scale extremes - inputs spanning many orders of magnitude
# ============================================================
def test_scale_extreme_inputs_radial():
    """Inputs spanning ~1e3 ratio (still well inside CBC default
    tolerance). CBC reliably solves this; pathological extremes
    > 1e4 are handled by test_scale_extreme_inputs_documented_limit."""
    rng = np.random.default_rng(0)
    n = 8
    X = np.column_stack([
        rng.uniform(1, 10, size=n),
        rng.uniform(1e3, 1e4, size=n),
    ])
    Y = rng.uniform(1, 100, size=(n, 2))
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert _is_finite_in_unit_interval(res.efficiency)
    assert np.isfinite(res.efficiency).all()


def test_scale_extreme_inputs_documented_limit():
    """Inputs with > 1e8 scale ratio: solver may return NaN (documented
    limitation). pydeax must NOT crash; users should column-scale data
    before fitting."""
    rng = np.random.default_rng(0)
    n = 6
    X = np.column_stack([
        rng.uniform(1, 10, size=n),
        rng.uniform(1e9, 1e10, size=n),
    ])
    Y = rng.uniform(1, 100, size=(n, 2))
    # Should not raise; either returns finite or NaN
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    # Contract: every entry is either finite-and-in-[0,1] or NaN
    eff = res.efficiency
    finite = eff[np.isfinite(eff)]
    if len(finite) > 0:
        assert (finite >= -1e-6).all() and (finite <= 1.0 + 1e-3).all()


def test_scale_extreme_outputs_sbm():
    """SBM with output scale ratio of ~1e3 - within CBC tolerance."""
    rng = np.random.default_rng(0)
    n = 6
    X = rng.uniform(1, 10, size=(n, 2))
    Y = np.column_stack([
        rng.uniform(1, 10, size=n),
        rng.uniform(1e3, 1e4, size=n),
    ])
    res = _safe_run(pydeax.sbm, X, Y, orientation="input", rts="vrs")
    assert _is_finite_in_unit_interval(res.efficiency)


# ============================================================
# 2. Near-zero positive values (still legal but tiny)
# ============================================================
def test_tiny_positive_values():
    """All inputs in 1e-10 .. 1e-9 range. SBM must not divide by zero."""
    rng = np.random.default_rng(0)
    X = rng.uniform(1e-10, 1e-9, size=(8, 2))
    Y = rng.uniform(1e-10, 1e-9, size=(8, 1))
    res = _safe_run(pydeax.sbm, X, Y, orientation="input")
    assert np.isfinite(res.efficiency).all()
    assert _is_finite_in_unit_interval(res.efficiency)


# ============================================================
# 3. Collinear inputs (linearly dependent columns)
# ============================================================
def test_perfectly_collinear_inputs():
    """x2 = 2 * x1 exactly. The LP is rank-deficient but should still
    produce sensible CCR scores."""
    rng = np.random.default_rng(0)
    x1 = rng.uniform(1, 10, size=8)
    X = np.column_stack([x1, 2 * x1])
    Y = rng.uniform(1, 100, size=(8, 1))
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert np.isfinite(res.efficiency).all()
    assert _is_finite_in_unit_interval(res.efficiency)


def test_near_collinear_inputs():
    """x2 = 2*x1 + tiny noise. Conditioning is bad but not singular."""
    rng = np.random.default_rng(0)
    x1 = rng.uniform(1, 10, size=8)
    X = np.column_stack([x1, 2 * x1 + rng.normal(0, 1e-6, size=8)])
    Y = rng.uniform(1, 100, size=(8, 1))
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert _is_finite_in_unit_interval(res.efficiency)


# ============================================================
# 4. Constant columns
# ============================================================
def test_constant_input_column():
    """One input column has the same value for every DMU.
    The constant column carries no discriminative info but the LP
    should still be solvable."""
    n = 8
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(1, 10, n), np.full(n, 5.0)])
    Y = rng.uniform(1, 100, size=(n, 1))
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert _is_finite_in_unit_interval(res.efficiency)


def test_constant_output_column():
    n = 8
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 10, size=(n, 2))
    Y = np.column_stack([rng.uniform(1, 100, n), np.full(n, 50.0)])
    res = _safe_run(pydeax.bcc, X, Y, orientation="input")
    assert _is_finite_in_unit_interval(res.efficiency)


# ============================================================
# 5. Tiny n / extreme dimensions
# ============================================================
def test_single_dmu():
    """n=1: the single DMU is trivially efficient."""
    X = np.array([[5.0, 3.0]])
    Y = np.array([[10.0]])
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert res.efficiency.shape == (1,)
    assert res.efficiency[0] == pytest.approx(1.0, abs=1e-6)


def test_two_dmus():
    """n=2 - one of them must be efficient."""
    X = np.array([[1.0], [2.0]])
    Y = np.array([[1.0], [1.5]])
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert (res.efficiency >= 0.5 - 1e-6).all()
    assert max(res.efficiency) == pytest.approx(1.0, abs=1e-6)


def test_more_vars_than_dmus():
    """Severely under-determined: 4 inputs + 4 outputs but only 3 DMUs.
    Many DEA papers warn against this rule-of-thumb-violation but the
    LP should still solve."""
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 10, size=(3, 4))
    Y = rng.uniform(1, 100, size=(3, 4))
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert _is_finite_in_unit_interval(res.efficiency)
    # When n <= m + s, every DMU is typically efficient
    assert (res.efficiency >= 0.99).all()


# ============================================================
# 6. Tied DMUs (identical rows)
# ============================================================
def test_all_identical_dmus():
    """Every DMU is the same point. All should be efficient."""
    X = np.tile([[2.0, 3.0]], (6, 1))
    Y = np.tile([[5.0]], (6, 1))
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    np.testing.assert_allclose(res.efficiency, 1.0, atol=1e-6)


def test_two_clusters_of_identical_dmus():
    """Half the DMUs at point A, half at point B."""
    A_X = np.tile([[1.0, 2.0]], (4, 1))
    B_X = np.tile([[2.0, 4.0]], (4, 1))
    A_Y = np.tile([[2.0]], (4, 1))
    B_Y = np.tile([[3.0]], (4, 1))
    X = np.vstack([A_X, B_X])
    Y = np.vstack([A_Y, B_Y])
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    # All A DMUs same eff; all B DMUs same eff
    np.testing.assert_allclose(res.efficiency[:4],
                                 res.efficiency[0], atol=1e-6)
    np.testing.assert_allclose(res.efficiency[4:],
                                 res.efficiency[4], atol=1e-6)


# ============================================================
# 7. Larger n (performance & correctness)
# ============================================================
def test_n100_simple():
    """100 DMUs, 2 inputs, 1 output. Just check it finishes & invariants."""
    rng = np.random.default_rng(0)
    n = 100
    X = rng.uniform(1, 10, size=(n, 2))
    Y = (X.sum(axis=1) ** 0.5).reshape(-1, 1) + rng.normal(0, 0.05, (n, 1))
    Y = np.maximum(Y, 0.1)
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert _is_finite_in_unit_interval(res.efficiency)


# ============================================================
# 8. Asymmetric scale (each input on different magnitude)
# ============================================================
def test_per_column_distinct_scales():
    """Each of three inputs has its own order of magnitude.
    Kept within the CBC-safe range (no column ratio above 1e4)."""
    rng = np.random.default_rng(0)
    n = 12
    X = np.column_stack([
        rng.uniform(1e0, 1e1, n),
        rng.uniform(1e2, 1e3, n),
        rng.uniform(1e3, 1e4, n),
    ])
    Y = rng.uniform(1, 100, size=(n, 2))
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    assert _is_finite_in_unit_interval(res.efficiency)


# ============================================================
# 9. Sparse data (many zeros are allowed in CCR but not SBM)
# ============================================================
def test_zeros_in_inputs_ccr_handles():
    """CCR allows zero inputs (the LP just ignores those constraints
    where x_o = 0). Standard SBM does not (would divide by zero)."""
    X = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Y = np.array([[1.0], [1.0], [2.0]])
    res = _safe_run(pydeax.ccr, X, Y, orientation="input")
    # Should not crash; finite
    assert np.isfinite(res.efficiency).all() or np.isnan(res.efficiency).all()


def test_sbm_with_zeros_returns_nan_for_those_rows():
    """SBM divides by x_o, so DMUs with zero inputs get NaN."""
    X = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 2.0]])
    Y = np.array([[1.0], [2.0], [3.0]])
    res = _safe_run(pydeax.sbm, X, Y, orientation="input", rts="crs")
    # Row 0 has zero input -> NaN expected
    assert np.isnan(res.efficiency[0])
    # Rows 1, 2 should be finite
    assert np.isfinite(res.efficiency[1:]).all()


# ============================================================
# 10. Negative values rejection (safety contract)
# ============================================================
def test_ccr_rejects_negatives():
    """Standard CCR should refuse negative data via validate_io."""
    X = np.array([[1.0], [2.0]])
    Y = np.array([[1.0], [-0.5]])
    with pytest.raises(ValueError, match="Negative"):
        pydeax.ccr(X, Y)


def test_rdm_accepts_negatives():
    """RDM is the model designed for negative data; must accept."""
    X = np.array([[1.0], [2.0], [3.0]])
    Y = np.array([[1.0], [-0.5], [2.0]])
    res = _safe_run(pydeax.rdm, X, Y, rts="vrs")
    assert np.isfinite(res.efficiency).all()


# ============================================================
# 11. RTS family agreement (smoke check on a regular dataset)
# ============================================================
def test_rts_ordering_invariants():
    """For the same data, theta_CRS <= theta_NIRS, theta_NDRS <= theta_VRS.

    (Smaller reference set -> smaller efficiency.)
    """
    rng = np.random.default_rng(0)
    n = 10
    X = rng.uniform(1, 10, size=(n, 2))
    Y = rng.uniform(1, 100, size=(n, 1))

    crs  = _safe_run(pydeax.ccr,  X, Y, orientation="input").efficiency
    nirs = _safe_run(pydeax.nirs, X, Y, orientation="input").efficiency
    ndrs = _safe_run(pydeax.ndrs, X, Y, orientation="input").efficiency
    vrs  = _safe_run(pydeax.bcc,  X, Y, orientation="input").efficiency

    # Standard ordering of feasible regions:
    #   T_CRS subseteq T_NIRS subseteq T_VRS
    #   T_CRS subseteq T_NDRS subseteq T_VRS
    # Smaller technology -> smaller efficiency
    assert (crs <= nirs + 1e-6).all()
    assert (crs <= ndrs + 1e-6).all()
    assert (nirs <= vrs + 1e-6).all()
    assert (ndrs <= vrs + 1e-6).all()
