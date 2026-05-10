"""Tests for DEA hypothesis tests."""
import numpy as np
import pytest

from pydeax.stats import (banker_rts_test, simar_wilson_rts_test,
                            banker_group_test, ks_efficiency_test,
                            mannwhitney_efficiency_test, li_density_test)
from pydeax import bcc, ccr


# ---------- fixtures
@pytest.fixture
def crs_data():
    """Linear (CRS-friendly) data: y = x with small noise."""
    rng = np.random.default_rng(0)
    n = 30
    X = rng.uniform(1, 10, size=(n, 1))
    Y = X * (0.9 + rng.uniform(0, 0.1, size=(n, 1)))  # near-CRS frontier
    return X, Y


@pytest.fixture
def vrs_data():
    """Concave (VRS-favouring) data: y = sqrt(x)."""
    rng = np.random.default_rng(0)
    n = 30
    X = rng.uniform(1, 100, size=(n, 1))
    Y = np.sqrt(X) * (0.95 + rng.uniform(0, 0.05, size=(n, 1)))
    return X, Y


@pytest.fixture
def two_groups_same_tech():
    """Two groups drawn from the same DGP."""
    rng = np.random.default_rng(0)
    n = 25
    X1 = rng.uniform(1, 10, size=(n, 1))
    Y1 = X1 * (0.85 + rng.uniform(0, 0.1, size=(n, 1)))
    X2 = rng.uniform(1, 10, size=(n, 1))
    Y2 = X2 * (0.85 + rng.uniform(0, 0.1, size=(n, 1)))
    X = np.vstack([X1, X2])
    Y = np.vstack([Y1, Y2])
    g = np.array(["A"] * n + ["B"] * n)
    return X, Y, g


@pytest.fixture
def two_groups_different_tech():
    """Two groups with clearly different productivities."""
    rng = np.random.default_rng(0)
    n = 25
    # Group A: efficient
    X1 = rng.uniform(1, 10, size=(n, 1))
    Y1 = X1 * (0.95 + rng.uniform(0, 0.05, size=(n, 1)))
    # Group B: less productive (50% of group A's output for same input)
    X2 = rng.uniform(1, 10, size=(n, 1))
    Y2 = X2 * (0.45 + rng.uniform(0, 0.05, size=(n, 1)))
    X = np.vstack([X1, X2])
    Y = np.vstack([Y1, Y2])
    g = np.array(["A"] * n + ["B"] * n)
    return X, Y, g


# ---------- Banker RTS test
def test_banker_rts_runs(crs_data):
    X, Y = crs_data
    res = banker_rts_test(X, Y, distribution="exponential")
    assert {"statistic", "p_value", "df_num", "df_den"}.issubset(res)
    assert res["statistic"] >= 0
    assert 0 <= res["p_value"] <= 1


def test_banker_rts_half_normal(crs_data):
    X, Y = crs_data
    res = banker_rts_test(X, Y, distribution="half-normal")
    assert res["test"].endswith("(half-normal)")


def test_banker_rts_invalid_distribution(crs_data):
    X, Y = crs_data
    with pytest.raises(ValueError, match="distribution"):
        banker_rts_test(X, Y, distribution="potato")


def test_banker_rts_detects_vrs_better(vrs_data):
    """On strongly concave VRS data, p_value should be small."""
    X, Y = vrs_data
    res = banker_rts_test(X, Y, distribution="exponential")
    # CRS efficiency << VRS efficiency, so u_CRS >> u_VRS, T large -> small p
    assert res["mean_eff_crs"] < res["mean_eff_vrs"]
    # Don't assert p<0.05 (depends on noise), but T should be > 1
    assert res["statistic"] > 1.0


# ---------- Simar-Wilson bootstrap RTS test
def test_simar_wilson_rts_runs(crs_data):
    X, Y = crs_data
    res = simar_wilson_rts_test(X, Y, B=20, random_state=0)
    assert {"statistic", "p_value", "n_bootstrap"}.issubset(res)
    assert 0 <= res["p_value"] <= 1
    assert res["n_bootstrap"] == 20


def test_simar_wilson_statistic_below_one_for_vrs(vrs_data):
    """For VRS data, S = mean(eff_CRS / eff_VRS) should be << 1
    (CRS scores are smaller than VRS scores)."""
    X, Y = vrs_data
    res = simar_wilson_rts_test(X, Y, B=20, random_state=0)
    assert res["statistic"] < 1.0


# ---------- Banker group F-test
def test_banker_group_runs(two_groups_same_tech):
    X, Y, g = two_groups_same_tech
    res = banker_group_test(X, Y, g, model="bcc")
    assert {"groups", "reject_at_5pct"}.issubset(res)
    assert set(res["groups"].keys()) == {"A", "B"}
    for v in res["groups"].values():
        assert 0 <= v["p_value"] <= 1


def test_banker_group_rejects_when_diff(two_groups_different_tech):
    X, Y, g = two_groups_different_tech
    res = banker_group_test(X, Y, g, model="bcc",
                              distribution="exponential")
    # Group B has much lower productivity -> when tested against the
    # pooled frontier, B's u_pool is much larger than u_own (own frontier
    # only sees the bad group, so they look efficient relative to that).
    # We expect at least one group to reject.
    assert res["reject_at_5pct"]


def test_banker_group_invalid_groups(two_groups_same_tech):
    X, Y, _ = two_groups_same_tech
    g3 = np.array(["A", "B", "C"] * (len(X) // 3) + ["A"])
    with pytest.raises(ValueError, match="2 groups"):
        banker_group_test(X, Y, g3)


# ---------- KS, Mann-Whitney
def test_ks_runs(two_groups_same_tech):
    X, Y, g = two_groups_same_tech
    res = ks_efficiency_test(X, Y, g)
    assert "statistic" in res and "p_value" in res
    assert 0 <= res["p_value"] <= 1


def test_ks_detects_difference(two_groups_different_tech):
    X, Y, g = two_groups_different_tech
    res = ks_efficiency_test(X, Y, g)
    # Strong productivity difference -> KS should detect at p<0.05
    assert res["p_value"] < 0.05


def test_mannwhitney_runs(two_groups_same_tech):
    X, Y, g = two_groups_same_tech
    res = mannwhitney_efficiency_test(X, Y, g)
    assert 0 <= res["p_value"] <= 1


def test_mannwhitney_detects_difference(two_groups_different_tech):
    X, Y, g = two_groups_different_tech
    res = mannwhitney_efficiency_test(X, Y, g)
    assert res["p_value"] < 0.05


# ---------- Li density test
def test_li_density_basic():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.5, 1.0, size=40)
    b = rng.uniform(0.5, 1.0, size=40)  # same DGP
    res = li_density_test(a, b, B=100, random_state=0)
    assert "statistic" in res and "p_value" in res
    # Same distribution -> p should be > 0.05 most of the time
    assert res["p_value"] > 0.05


def test_li_density_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.6, 1.0, size=50)
    b = rng.uniform(0.2, 0.6, size=50)  # very different distribution
    res = li_density_test(a, b, B=100, random_state=0)
    # Different distributions -> reject
    assert res["reject_at_5pct"]


def test_li_density_too_small():
    a = np.array([0.5, 0.6])
    b = np.array([0.7, 0.8])
    with pytest.raises(ValueError, match="3 observations"):
        li_density_test(a, b)
