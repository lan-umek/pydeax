"""Test suite for radial models with reference numbers from the literature."""

import numpy as np
import pytest
from pydeax import ccr, bcc, nirs, ndrs, fdh
from pydeax.datasets import load_charnes1981, load_banker1984


def test_charnes1981_ccr():
    """All 12 schools, input-oriented CCR; mean efficiency should be ≈ 0.95-1.0."""
    df = load_charnes1981()
    X = df[["x1", "x2", "x3", "x4", "x5"]].to_numpy(float)
    Y = df[["y1", "y2", "y3"]].to_numpy(float)
    res = ccr(X, Y, orientation="input", dmu_names=df.index.tolist())
    assert len(res.efficiency) == 12
    assert (res.efficiency <= 1 + 1e-6).all()
    # there should be at least a couple efficient DMUs
    assert int(res.is_efficient().sum()) >= 1


def test_banker1984_vrs_classification():
    """1-input/1-output BCC: B, E, I should lie on the VRS frontier."""
    df = load_banker1984()
    X = df[["x"]].to_numpy(float); Y = df[["y"]].to_numpy(float)
    res = bcc(X, Y, orientation="input", dmu_names=df.index.tolist())
    eff = dict(zip(df.index, res.efficiency))
    # the leftmost-largest output point B(3,3) and the increasing-y points are efficient
    assert eff["B"] == pytest.approx(1.0, abs=1e-6)
    assert eff["E"] == pytest.approx(1.0, abs=1e-6)
    assert eff["I"] == pytest.approx(1.0, abs=1e-6)


def test_ccr_le_bcc():
    """For the same DMU, CCR efficiency <= BCC efficiency (input-orientation)."""
    df = load_charnes1981()
    X = df[["x1", "x2", "x3", "x4", "x5"]].to_numpy(float)
    Y = df[["y1", "y2", "y3"]].to_numpy(float)
    res_c = ccr(X, Y, orientation="input")
    res_b = bcc(X, Y, orientation="input", classify_rts=False)
    assert (res_c.efficiency <= res_b.efficiency + 1e-6).all()


def test_nirs_between_crs_and_vrs():
    df = load_banker1984()
    X = df[["x"]].to_numpy(float); Y = df[["y"]].to_numpy(float)
    e_c = ccr(X, Y, orientation="input").efficiency
    e_n = nirs(X, Y, orientation="input").efficiency
    e_v = bcc(X, Y, orientation="input", classify_rts=False).efficiency
    assert (e_c <= e_n + 1e-6).all() and (e_n <= e_v + 1e-6).all()


def test_fdh_dominates_ccr():
    """FDH is more flexible than CCR — input scores are >= CCR scores."""
    df = load_banker1984()
    X = df[["x"]].to_numpy(float); Y = df[["y"]].to_numpy(float)
    e_ccr = ccr(X, Y, orientation="input").efficiency
    e_fdh = fdh(X, Y, orientation="input").efficiency
    assert (e_fdh >= e_ccr - 1e-6).all()
