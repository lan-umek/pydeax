"""Tests for cat-9 statistical extensions."""
import pytest
import numpy as np
import pandas as pd

from pydeax.stats import (detect_anomalies, forecast_efficiency_panel,
                            first_order_dominance, second_order_dominance)
from pydeax.causal import ipw_efficiency, doubly_robust_efficiency


# ---------- Anomaly detection
def test_anomaly_isolation_forest_runs():
    rng = np.random.default_rng(0)
    eff = rng.uniform(0.7, 1.0, 30)
    eff[5] = 0.1   # injected anomaly
    res = detect_anomalies(eff, contamination=0.1)
    assert res["n_flagged"] >= 1
    # The injected anomaly should be flagged
    assert res["is_anomaly"][5]


def test_anomaly_zscore():
    eff = np.array([0.95]*20 + [0.10])  # one extreme
    res = detect_anomalies(eff, method="zscore", z_threshold=2.0)
    assert res["is_anomaly"][20]
    assert res["n_flagged"] == 1


def test_anomaly_invalid_method():
    eff = np.random.default_rng(0).uniform(0.5, 1.0, 10)
    with pytest.raises(ValueError, match="Unknown method"):
        detect_anomalies(eff, method="psychic")


def test_anomaly_with_slacks():
    """Slacks add features to the anomaly detector."""
    rng = np.random.default_rng(0)
    n = 25
    eff = rng.uniform(0.7, 1.0, n)
    sl_in = rng.uniform(0, 5, (n, 2)); sl_in[3] = [50, 80]   # injected
    res = detect_anomalies(eff, slacks_input=sl_in,
                              method="isolation_forest", contamination=0.15)
    assert res["is_anomaly"][3]


# ---------- Forecasting
def test_forecast_basic():
    rng = np.random.default_rng(0)
    panel = np.array([[0.7, 0.75, 0.8, 0.85],
                       [0.9, 0.92, 0.94, 0.96],
                       [0.6, 0.65, 0.7, 0.72]])  # 3 DMUs, 4 periods
    df = forecast_efficiency_panel(panel, horizon=2)
    # 3 DMUs * (4 history + 2 forecast) = 18 rows
    assert len(df) == 18
    assert (df["kind"] == "forecast").sum() == 6


def test_forecast_methods():
    panel = np.tile(np.linspace(0.5, 0.95, 5), (3, 1))   # 3 DMUs, 5 periods
    for method in ["exp_smoothing", "linear", "naive"]:
        df = forecast_efficiency_panel(panel, horizon=3, method=method)
        assert "efficiency" in df.columns
        assert (df["kind"] == "forecast").sum() == 9


def test_forecast_period_names():
    panel = np.array([[0.5, 0.6, 0.7]])
    df = forecast_efficiency_panel(panel, horizon=2,
                                       dmu_names=["A"],
                                       period_names=[2020, 2021, 2022])
    forecast_periods = df[df["kind"] == "forecast"]["period"].tolist()
    assert forecast_periods == [2023, 2024]


def test_forecast_invalid_shape():
    with pytest.raises(ValueError, match="2-D"):
        forecast_efficiency_panel(np.array([0.5, 0.6, 0.7]), horizon=1)


# ---------- Stochastic dominance
def test_fsd_no_dominance_when_equal():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.5, 1.0, 50)
    b = rng.uniform(0.5, 1.0, 50)   # same DGP
    res = first_order_dominance(a, b, B=200, random_state=0)
    # p should be > 0.05 (cannot reject)
    assert res["p_value"] > 0.05


def test_fsd_detects_clear_dominance():
    a = np.array([0.9]*30 + [0.95]*20)   # high
    b = np.array([0.5]*30 + [0.55]*20)   # low
    res = first_order_dominance(a, b, B=200, random_state=0)
    # eff1 dominates eff2 -> reject H0 (no dominance)
    assert res["statistic"] > 0.5


def test_ssd_basic():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.6, 1.0, 30)
    b = rng.uniform(0.4, 0.9, 30)
    res = second_order_dominance(a, b, B=200, random_state=0)
    assert "statistic" in res and "p_value" in res
    assert 0 <= res["p_value"] <= 1


def test_dominance_too_few_obs():
    a = np.array([0.5, 0.6])
    b = np.array([0.7, 0.8])
    with pytest.raises(ValueError, match="3 observations"):
        first_order_dominance(a, b)


# ---------- IPW + DR
@pytest.fixture
def causal_data():
    rng = np.random.default_rng(0)
    n = 80
    X = rng.normal(0, 1, (n, 3))
    # Treatment depends on X (selection bias)
    propens = 1 / (1 + np.exp(-(0.5 * X[:, 0] + 0.3 * X[:, 1])))
    T = (rng.uniform(0, 1, n) < propens).astype(int)
    # Outcome: linear in X + true ATE = 0.1
    Y = 0.7 + 0.1 * T + 0.2 * X[:, 0] - 0.1 * X[:, 1] + rng.normal(0, 0.1, n)
    Y = np.clip(Y, 0.05, 0.99)
    return Y, T, X


def test_ipw_runs(causal_data):
    Y, T, X = causal_data
    res = ipw_efficiency(Y, T, X)
    assert "ATE" in res and "SE" in res
    # ATE within reasonable bounds (true = 0.10)
    assert -0.5 < res["ATE"] < 0.5


def test_doubly_robust_runs(causal_data):
    Y, T, X = causal_data
    res = doubly_robust_efficiency(Y, T, X, outcome_model="linear")
    assert "ATE" in res
    # CI is a tuple
    assert len(res["ci95"]) == 2


def test_doubly_robust_random_forest(causal_data):
    Y, T, X = causal_data
    res = doubly_robust_efficiency(Y, T, X, outcome_model="rf")
    assert "ATE" in res


def test_dr_too_few_in_one_group():
    Y = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    T = np.array([0, 0, 0, 0, 1])  # only 1 treated
    X = np.array([[1], [2], [3], [4], [5]])
    with pytest.raises(ValueError, match="3 observations"):
        doubly_robust_efficiency(Y, T, X)
