"""Smoke tests for the new XAI / ML / causal / composite / scenario modules."""
import numpy as np
import pandas as pd
import pytest

from pydeax import bcc
from pydeax.datasets import load_hospitals, load_countries_eu
from pydeax.xai import shap_efficiency, counterfactual_target, peer_influence
from pydeax.ml import dea_tree, peer_embedding, efficiency_clustering
from pydeax.causal import did_efficiency, psm_match
from pydeax.composite import bod_composite
from pydeax.scenario import what_if, monte_carlo, compute_hash, ReproRecord


@pytest.fixture(scope="module")
def hospital_result():
    df = load_hospitals().reset_index().set_index("DMU")
    X = df[["x_doctors", "x_beds"]].to_numpy(float)
    Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
    res = bcc(X, Y, classify_rts=False, dmu_names=df.index.tolist(),
              input_names=["doctors", "beds"],
              output_names=["outpatients", "inpatients"])
    return df, X, Y, res


def test_shap_efficiency(hospital_result):
    df, X, Y, _ = hospital_result
    s = shap_efficiency(X, Y, dmu=0, input_names=["doctors", "beds"],
                         output_names=["outpatients", "inpatients"], rts="vrs")
    assert "shap_value" in s.columns


def test_counterfactual(hospital_result):
    df, X, Y, _ = hospital_result
    c = counterfactual_target(X, Y, dmu=0, rts="vrs",
                                input_names=["doctors", "beds"],
                                output_names=["outpatients", "inpatients"])
    assert "current" in c.columns and "target" in c.columns


def test_peer_influence(hospital_result):
    _, _, _, res = hospital_result
    pi = peer_influence(res, dmu=0)
    if not pi.empty:
        assert (pi["lambda"] > 0).all()


def test_dea_tree(hospital_result):
    df, _, _, res = hospital_result
    t = dea_tree(res.efficiency, df[["x_doctors", "x_beds"]], max_depth=3)
    assert "feature_importance" in t


def test_peer_embedding(hospital_result):
    _, _, _, res = hospital_result
    emb = peer_embedding(res, method="pca", random_state=0)
    assert emb.shape[1] >= 2


def test_efficiency_clustering(hospital_result):
    _, _, _, res = hospital_result
    cl = efficiency_clustering(res, k=2, random_state=0)
    assert "cluster" in cl.columns
    assert cl["cluster"].nunique() <= 2


def test_did_efficiency():
    rng = np.random.default_rng(0)
    n = 30
    e_pre = rng.uniform(0.6, 1.0, n)
    treated = (rng.random(n) < 0.5).astype(int)
    e_post = e_pre + 0.05 * treated + 0.02 * rng.standard_normal(n)
    out = did_efficiency(e_pre, e_post, treated)
    assert "att" in out
    assert isinstance(out["table"], pd.DataFrame)


def test_psm_match():
    rng = np.random.default_rng(1)
    n = 40
    treated = (rng.random(n) < 0.4).astype(int)
    X = rng.normal(0, 1, size=(n, 2))
    out = psm_match(treated, X, k_neighbors=1)
    assert "propensity" in out.columns


def test_bod_composite():
    df = load_countries_eu()
    Y = df[["y_gdp_per_capita_kusd", "y_export_pct_gdp",
             "y_innovation_index"]].to_numpy(float)
    out = bod_composite(Y, dmu_names=df.index.tolist(),
                          indicator_names=["gdp", "exp", "innov"])
    assert "BoD_score" in out.columns
    assert (out["BoD_score"].dropna() <= 1.0 + 1e-6).all()


def test_what_if(hospital_result):
    df, X, Y, _ = hospital_result
    out = what_if(X, Y, perturb_inputs={0: 1.10}, dmu_names=df.index.tolist())
    assert "delta" in out.columns


def test_monte_carlo(hospital_result):
    df, X, Y, _ = hospital_result
    out = monte_carlo(X, Y, B=20, sigma_pct=3.0, random_state=0,
                       dmu_names=df.index.tolist())
    assert "mean" in out.columns


def test_repro_hash():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 5, (10, 2)); Y = rng.uniform(1, 5, (10, 1))
    h1 = compute_hash(inputs=X, outputs=Y, model="CCR", parameters={"o": "input"})
    h2 = compute_hash(inputs=X, outputs=Y, model="CCR", parameters={"o": "input"})
    assert h1 == h2  # deterministic
    rec = ReproRecord.from_inputs(X, Y, model="CCR", parameters={"o": "input"})
    assert len(rec.hash) == 64
