"""Tests for the pydeax.stats module."""

import numpy as np
import pandas as pd
import pytest

from pydeax import bcc
from pydeax.stats import (correlation_matrix, correlation_with_efficiency,
                          compare_groups, compare_efficient_vs_inefficient,
                          ols_efficiency, tobit_efficiency, logit_efficiency,
                          distribution_tests, jackknife, variable_importance)
from pydeax.datasets import load_hospitals


@pytest.fixture(scope="module")
def hospital_result():
    df = load_hospitals().reset_index().set_index("DMU")
    X = df[["x_doctors", "x_beds"]].to_numpy(float)
    Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
    res = bcc(X, Y, orientation="input", classify_rts=False,
              dmu_names=df.index.tolist(),
              input_names=["doctors", "beds"],
              output_names=["outpatients", "inpatients"])
    return df, res


def test_correlation_matrix(hospital_result):
    df, _ = hospital_result
    out = correlation_matrix(df, method="pearson")
    assert out["corr"].shape == (4, 4)
    assert np.allclose(np.diag(out["corr"].to_numpy()), 1.0)
    assert (out["pvalues"] >= 0).all().all()


def test_correlation_with_efficiency(hospital_result):
    df, res = hospital_result
    out = correlation_with_efficiency(res.efficiency, df)
    # All four columns should be present
    assert set(out.index) == set(df.columns)
    assert out["r"].between(-1, 1).all()


def test_compare_groups_two_samples():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 30); b = rng.normal(0.7, 1, 30)
    res = compare_groups(np.r_[a, b], np.r_[np.zeros(30), np.ones(30)])
    assert res["test"] in ("t", "welch", "mannwhitney")
    assert 0 <= res["p_value"] <= 1
    # the means clearly differ -> reject
    assert res["p_value"] < 0.05


def test_compare_efficient_vs_inefficient(hospital_result):
    df, res = hospital_result
    out = compare_efficient_vs_inefficient(res.efficiency, df)
    assert "p_value" in out.columns
    assert (out["n_efficient"] + out["n_inefficient"] >= 0).all()


def test_ols_efficiency(hospital_result):
    df, res = hospital_result
    out = ols_efficiency(res.efficiency, df[["x_doctors", "x_beds"]])
    assert "summary_df" in out
    assert 0 <= out["r_squared"] <= 1


def test_tobit_efficiency(hospital_result):
    df, res = hospital_result
    out = tobit_efficiency(res.efficiency, df[["x_doctors", "x_beds"]])
    assert out["model"] == "Tobit"
    assert out["sigma"] > 0


def test_logit_efficiency():
    rng = np.random.default_rng(0)
    n = 60
    z = rng.normal(0, 1, n)
    # Probabilistic threshold so we don't get perfect separation
    p_eff = 1.0 / (1.0 + np.exp(-(0.8 * z - 0.3)))
    is_eff = rng.random(n) < p_eff
    eff = np.where(is_eff, 1.0, 0.5 + 0.3 * rng.random(n))
    out = logit_efficiency(eff, z.reshape(-1, 1), names=["z"])
    assert out["model"] == "Logit"
    assert "odds_ratio" in out


def test_distribution_tests(hospital_result):
    _, res = hospital_result
    d = distribution_tests(res.efficiency)
    assert d["n"] > 0
    assert 0 <= d["mass_at_1"] <= 1
    assert "mean" in d


def test_jackknife_shape(hospital_result):
    df, _ = hospital_result
    X = df[["x_doctors", "x_beds"]].to_numpy(float)
    Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
    out = jackknife(X, Y, dmu_names=df.index.tolist())
    assert len(out) == len(df)


def test_variable_importance(hospital_result):
    df, _ = hospital_result
    X = df[["x_doctors", "x_beds"]].to_numpy(float)
    Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
    out = variable_importance(X, Y,
                               input_names=["doctors", "beds"],
                               output_names=["outpatients", "inpatients"],
                               dmu_names=df.index.tolist())
    assert "delta_mean_eff" in out.columns
    assert (out["role"].isin(["input", "output"])).all()
