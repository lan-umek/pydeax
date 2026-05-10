"""Tests for Hicks-Moorsteen and Färe-Primont productivity indices."""
import numpy as np
import pytest

from pydeax import hicks_moorsteen, fare_primont, malmquist


@pytest.fixture
def stable_panel():
    """3 periods, 4 DMUs, 1 input, 1 output. Stable technology (no growth)."""
    X = np.array([[1.], [2.], [3.], [4.]])
    Y = np.array([[1.], [2.], [3.], [4.]])
    return [X, X, X], [Y, Y, Y]


@pytest.fixture
def growing_panel():
    """3 periods. From t to t+1, all DMUs' outputs grow by ~30%
    (clear productivity growth)."""
    X = np.array([[1.], [2.], [3.], [4.]])
    Y_t0 = X * 1.0
    Y_t1 = X * 1.3
    Y_t2 = X * 1.7
    return [X, X, X], [Y_t0, Y_t1, Y_t2]


@pytest.fixture
def declining_panel():
    """Productivity decline."""
    X = np.array([[1.], [2.], [3.], [4.]])
    return [X, X, X], [X * 1.0, X * 0.8, X * 0.6]


# ---------- Hicks-Moorsteen
def test_hm_runs(stable_panel):
    Xs, Ys = stable_panel
    df = hicks_moorsteen(Xs, Ys, rts="vrs")
    assert {"DMU", "period_from", "period_to", "HM", "HM_O", "HM_I"}.issubset(df.columns)
    assert len(df) == 4 * 2  # 4 DMUs x 2 transitions


def test_hm_stable_returns_one(stable_panel):
    """Identical periods -> HM should be ~1 for all DMUs."""
    Xs, Ys = stable_panel
    df = hicks_moorsteen(Xs, Ys, rts="vrs")
    finite = df["HM"].dropna()
    np.testing.assert_allclose(finite, 1.0, atol=1e-3)


def test_hm_growth_above_one(growing_panel):
    """Growing panel -> HM > 1 (productivity growth)."""
    Xs, Ys = growing_panel
    df = hicks_moorsteen(Xs, Ys, rts="vrs")
    finite = df["HM"].dropna()
    assert finite.mean() > 1.0


def test_hm_decline_below_one(declining_panel):
    """Declining panel -> HM < 1."""
    Xs, Ys = declining_panel
    df = hicks_moorsteen(Xs, Ys, rts="vrs")
    finite = df["HM"].dropna()
    assert finite.mean() < 1.0


def test_hm_decomposition_consistency(growing_panel):
    """HM = HM_O / HM_I (within numerical tolerance)."""
    Xs, Ys = growing_panel
    df = hicks_moorsteen(Xs, Ys, rts="vrs")
    df_clean = df.dropna(subset=["HM", "HM_O", "HM_I"])
    np.testing.assert_allclose(df_clean["HM"],
                                 df_clean["HM_O"] / df_clean["HM_I"],
                                 rtol=1e-6)


def test_hm_period_names(growing_panel):
    Xs, Ys = growing_panel
    df = hicks_moorsteen(Xs, Ys, rts="vrs",
                           dmu_names=["A", "B", "C", "D"],
                           period_names=["2020", "2021", "2022"])
    assert set(df["DMU"].unique()) == {"A", "B", "C", "D"}
    assert set(df["period_from"]) == {"2020", "2021"}
    assert set(df["period_to"]) == {"2021", "2022"}


# ---------- Färe-Primont
def test_fp_runs(stable_panel):
    Xs, Ys = stable_panel
    df = fare_primont(Xs, Ys, rts="crs")
    assert {"DMU", "period", "TFP", "efficiency_metafrontier"}.issubset(df.columns)
    assert len(df) == 4 * 3  # 4 DMUs x 3 periods


def test_fp_stable_TFP_constant(stable_panel):
    """Stable technology -> TFP should be the same in every period
    for the same DMU."""
    Xs, Ys = stable_panel
    df = fare_primont(Xs, Ys, rts="crs")
    for dmu in df["DMU"].unique():
        tfp_dmu = df[df["DMU"] == dmu]["TFP"].dropna().values
        if len(tfp_dmu) >= 2:
            assert tfp_dmu.std() < 1e-3


def test_fp_growth_increases_TFP(growing_panel):
    """Growth -> TFP should rise across periods (mean across DMUs)."""
    Xs, Ys = growing_panel
    df = fare_primont(Xs, Ys, rts="crs")
    means = df.dropna().groupby("period")["TFP"].mean().values
    # Mean TFP should be increasing across periods
    assert means[1] > means[0]
    assert means[2] > means[1]


# ---------- Sanity
def test_hm_matches_malmquist_direction(growing_panel):
    """HM and Malmquist should agree on direction (both > 1 for growth)."""
    Xs, Ys = growing_panel
    hm = hicks_moorsteen(Xs, Ys, rts="vrs")
    mq = malmquist(Xs, Ys)
    hm_mean = hm["HM"].dropna().mean()
    mq_mean = float(np.nanmean(mq.mi)) if hasattr(mq, "mi") else np.nan
    if np.isfinite(mq_mean):
        # Both should agree on direction (growth)
        assert (hm_mean > 1) == (mq_mean > 1)


def test_panel_too_short():
    X = [np.array([[1.0]])]
    Y = [np.array([[1.0]])]
    with pytest.raises(ValueError, match="two periods"):
        hicks_moorsteen(X, Y)
