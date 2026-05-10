"""Tests for the YAML-driven experiment system."""
import json
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from pydeax.experiment import (Experiment, ExperimentResult,
                                 _hash_dataframe, _hash_dict, _load_data)


@pytest.fixture
def yaml_text():
    return """
name: test ccr
description: hospitals input-oriented CCR
data:
  source: builtin
  name: hospitals
roles:
  dmu: DMU
  inputs: [x_doctors, x_beds]
  outputs: [y_outpatients, y_inpatients]
model:
  name: ccr
  orientation: input
output:
  format: csv
"""


@pytest.fixture
def yaml_file(tmp_path, yaml_text):
    p = tmp_path / "exp.yaml"
    p.write_text(yaml_text)
    return p


# ---------- hash helpers
def test_hash_dataframe_stable():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    h1 = _hash_dataframe(df)
    h2 = _hash_dataframe(df.copy())
    assert h1 == h2
    assert len(h1) == 64  # SHA-256 hex


def test_hash_dataframe_different_for_different_data():
    df1 = pd.DataFrame({"a": [1.0, 2.0]})
    df2 = pd.DataFrame({"a": [1.0, 3.0]})
    assert _hash_dataframe(df1) != _hash_dataframe(df2)


def test_hash_dict_stable():
    d = {"model": "ccr", "rts": "crs", "B": 100}
    assert _hash_dict(d) == _hash_dict(d.copy())
    # Order doesn't matter (json sort_keys)
    d2 = {"B": 100, "model": "ccr", "rts": "crs"}
    assert _hash_dict(d) == _hash_dict(d2)


# ---------- data loaders
def test_load_builtin():
    df = _load_data({"source": "builtin", "name": "hospitals"})
    assert "x_doctors" in df.columns
    assert len(df) > 0


def test_load_invalid_source():
    with pytest.raises(ValueError, match="data source"):
        _load_data({"source": "from_alien_planet"})


def test_load_unknown_builtin():
    with pytest.raises(ValueError, match="unknown built-in"):
        _load_data({"source": "builtin", "name": "no_such_dataset"})


# ---------- Experiment construction
def test_experiment_from_yaml(yaml_file):
    exp = Experiment.from_yaml(str(yaml_file))
    assert exp.name == "test ccr"
    assert exp.model_spec["name"] == "ccr"
    assert "x_doctors" in exp.roles["inputs"]


def test_experiment_from_dict():
    spec = {
        "name": "x",
        "data": {"source": "builtin", "name": "hospitals"},
        "roles": {"dmu": "DMU", "inputs": ["x_doctors"], "outputs": ["y_outpatients"]},
        "model": {"name": "ccr"},
    }
    exp = Experiment.from_dict(spec)
    assert exp.name == "x"


def test_experiment_missing_required():
    with pytest.raises(ValueError, match="required block"):
        Experiment.from_dict({"name": "x"})


# ---------- run + save
def test_experiment_run_returns_result(yaml_file):
    exp = Experiment.from_yaml(str(yaml_file))
    res = exp.run()
    assert isinstance(res, ExperimentResult)
    assert res.efficiency is not None
    assert len(res.efficiency) == 16  # 16 hospitals
    assert res.summary["model"] == "ccr"
    assert "n_efficient" in res.summary
    assert len(res.data_hash) == 64
    assert len(res.config_hash) == 64


def test_experiment_save(tmp_path, yaml_file):
    exp = Experiment.from_yaml(str(yaml_file))
    exp.run()
    out = tmp_path / "results.csv"
    saved = exp.save(str(out))
    assert Path(saved).exists()
    df = pd.read_csv(saved)
    assert "efficiency" in df.columns
    assert len(df) == 16


def test_experiment_save_xlsx(tmp_path, yaml_file):
    exp = Experiment.from_yaml(str(yaml_file))
    exp.run()
    out = tmp_path / "results.xlsx"
    saved = exp.save(str(out))
    assert Path(saved).exists()


def test_experiment_save_json(tmp_path, yaml_file):
    exp = Experiment.from_yaml(str(yaml_file))
    exp.run()
    out = tmp_path / "results.json"
    saved = exp.save(str(out))
    assert Path(saved).exists()
    payload = json.loads(open(saved).read())
    assert isinstance(payload, dict)


def test_experiment_unknown_model(yaml_text):
    spec = {
        "name": "x",
        "data": {"source": "builtin", "name": "hospitals"},
        "roles": {"dmu": "DMU", "inputs": ["x_doctors"], "outputs": ["y_outpatients"]},
        "model": {"name": "non_existent_model"},
    }
    exp = Experiment.from_dict(spec)
    with pytest.raises(ValueError, match="unknown model"):
        exp.run()


def test_experiment_role_missing_column():
    spec = {
        "name": "x",
        "data": {"source": "builtin", "name": "hospitals"},
        "roles": {"dmu": "DMU", "inputs": ["bogus_col"], "outputs": ["y_outpatients"]},
        "model": {"name": "ccr"},
    }
    exp = Experiment.from_dict(spec)
    with pytest.raises(ValueError, match="role column"):
        exp.run()


# ---------- repro: same config -> same hashes
def test_experiment_repro_hashes_stable(yaml_file):
    e1 = Experiment.from_yaml(str(yaml_file)); r1 = e1.run()
    e2 = Experiment.from_yaml(str(yaml_file)); r2 = e2.run()
    assert r1.data_hash == r2.data_hash
    assert r1.config_hash == r2.config_hash
    np.testing.assert_allclose(r1.efficiency, r2.efficiency)


# ---------- verify_against
def test_experiment_verify_against(tmp_path, yaml_file):
    # Run once, save the efficiency as the "expected" CSV
    exp = Experiment.from_yaml(str(yaml_file))
    exp.run()
    expected_path = tmp_path / "expected.csv"
    exp.save(str(expected_path))
    # Re-run and verify
    exp2 = Experiment.from_yaml(str(yaml_file))
    exp2.run()
    cmp = exp2.verify_against(str(expected_path))
    assert cmp["passed"]
    assert cmp["max_abs_diff"] < 1e-9


def test_experiment_verify_against_with_perturbation(tmp_path, yaml_file):
    """Tampering with the expected CSV should make verify fail."""
    exp = Experiment.from_yaml(str(yaml_file))
    exp.run()
    expected_path = tmp_path / "expected.csv"
    exp.save(str(expected_path))
    # Perturb
    df = pd.read_csv(expected_path)
    df["efficiency"] = df["efficiency"] + 0.5
    df.to_csv(expected_path, index=False)
    exp2 = Experiment.from_yaml(str(yaml_file))
    exp2.run()
    cmp = exp2.verify_against(str(expected_path), atol=1e-3)
    assert not cmp["passed"]
