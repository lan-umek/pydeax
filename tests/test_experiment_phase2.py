"""Tests for Phase 2 of the experiment YAML system: Advanced models."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from pydeax.experiment import Experiment


HOSP_BASE = {
    "data": {"source": "builtin", "name": "hospitals"},
    "roles": {"dmu": "DMU",
                "inputs": ["x_doctors", "x_beds"],
                "outputs": ["y_outpatients", "y_inpatients"]},
}


# ---------- inverse DEA
def test_inverse_input_change_yaml():
    spec = dict(HOSP_BASE); spec["name"] = "inv_in"
    spec["model"] = {"name": "inverse_input_change", "dmu_index": 4,
                       "delta_outputs": [50, 0], "rts": "vrs"}
    res = Experiment.from_dict(spec).run()
    assert res.raw["feasible"]
    assert res.raw["delta_inputs"][0] >= 0  # need more inputs


def test_inverse_output_change_yaml():
    spec = dict(HOSP_BASE); spec["name"] = "inv_out"
    spec["model"] = {"name": "inverse_output_change", "dmu_index": 0,
                       "delta_inputs": [5, 30], "rts": "vrs"}
    res = Experiment.from_dict(spec).run()
    assert res.raw["feasible"]


def test_inverse_target_outputs_yaml_with_dmu_name():
    spec = dict(HOSP_BASE); spec["name"] = "inv_target"
    spec["model"] = {"name": "inverse_target_outputs", "dmu": "H05",
                       "target_outputs": [200, 100], "rts": "vrs"}
    res = Experiment.from_dict(spec).run()
    assert res.raw["feasible"]


def test_inverse_missing_required_raises():
    spec = dict(HOSP_BASE); spec["name"] = "x"
    spec["model"] = {"name": "inverse_input_change", "dmu_index": 0}
    with pytest.raises(ValueError, match="delta_outputs"):
        Experiment.from_dict(spec).run()


# ---------- centralized RA
@pytest.mark.parametrize("orient_name", ["centralized_input",
                                            "centralized_output"])
def test_centralized_yaml(orient_name):
    spec = dict(HOSP_BASE); spec["name"] = orient_name
    spec["model"] = {"name": orient_name, "rts": "vrs"}
    res = Experiment.from_dict(spec).run()
    assert res.raw["feasible"]
    assert "lambdas" in res.raw


# ---------- goal programming
def test_gp_dea_yaml():
    spec = dict(HOSP_BASE); spec["name"] = "gp"
    spec["model"] = {"name": "goal_programming_dea",
                       "target_inputs": [25, 200],
                       "target_outputs": [200, 100],
                       "input_penalty": "over",
                       "output_penalty": "under", "rts": "vrs"}
    res = Experiment.from_dict(spec).run()
    assert res.raw["feasible"]
    assert "total_deviation" in res.raw


def test_gp_dea_uses_means_when_targets_omitted():
    spec = dict(HOSP_BASE); spec["name"] = "gp_default"
    spec["model"] = {"name": "goal_programming_dea", "rts": "vrs"}
    res = Experiment.from_dict(spec).run()
    assert res.raw["feasible"]


# ---------- imprecise DEA
def test_imprecise_dea_yaml():
    spec = dict(HOSP_BASE); spec["name"] = "imp"
    spec["model"] = {"name": "imprecise_dea", "uncertainty_pct": 10,
                       "rts": "crs", "orientation": "input"}
    res = Experiment.from_dict(spec).run()
    assert "efficiency_low" in res.raw
    assert "efficiency_high" in res.raw
    # low <= high invariant
    assert (res.raw["efficiency_low"] <=
            res.raw["efficiency_high"] + 1e-6).all()


# ---------- conditional efficiency
@pytest.fixture
def hosp_with_z(tmp_path):
    """hospitals dataset + a synthetic urban_score Z column, saved to CSV."""
    from pydeax.datasets import load_hospitals
    df = load_hospitals().reset_index()
    df["urban_score"] = (df["x_beds"] / 200).round(2)
    df["size_group"] = (df["x_beds"] > df["x_beds"].median()).map(
        {True: "L", False: "S"})
    p = tmp_path / "hosp_z.csv"
    df.to_csv(p, index=False)
    return str(p)


def test_conditional_order_m_yaml(hosp_with_z):
    spec = {
        "name": "cond_m",
        "data": {"source": "csv", "path": hosp_with_z},
        "roles": {"dmu": "DMU",
                    "inputs": ["x_doctors", "x_beds"],
                    "outputs": ["y_outpatients", "y_inpatients"],
                    "conditions": ["urban_score"]},
        "model": {"name": "conditional_order_m", "m": 8, "B": 50,
                    "orientation": "input"},
    }
    res = Experiment.from_dict(spec).run()
    assert res.efficiency is not None and len(res.efficiency) == 16


def test_conditional_order_alpha_yaml(hosp_with_z):
    spec = {
        "name": "cond_a",
        "data": {"source": "csv", "path": hosp_with_z},
        "roles": {"dmu": "DMU",
                    "inputs": ["x_doctors", "x_beds"],
                    "outputs": ["y_outpatients", "y_inpatients"],
                    "conditions": ["urban_score"]},
        "model": {"name": "conditional_order_alpha", "alpha": 0.95,
                    "orientation": "input"},
    }
    res = Experiment.from_dict(spec).run()
    assert res.efficiency is not None


def test_conditional_without_conditions_raises():
    spec = dict(HOSP_BASE); spec["name"] = "no_cond"
    spec["model"] = {"name": "conditional_order_m"}
    with pytest.raises(ValueError, match="conditions"):
        Experiment.from_dict(spec).run()


# ---------- DEA hypothesis tests
@pytest.mark.parametrize("test_name,extra", [
    ("banker_rts_test",       {"distribution": "exponential",
                                 "orientation": "input"}),
    ("simar_wilson_rts_test", {"B": 30, "orientation": "input"}),
])
def test_rts_test_yaml(test_name, extra):
    spec = dict(HOSP_BASE); spec["name"] = test_name
    spec["model"] = {"name": test_name, **extra}
    res = Experiment.from_dict(spec).run()
    assert "p_value" in res.raw
    assert 0 <= res.raw["p_value"] <= 1


@pytest.mark.parametrize("test_name", ["banker_group_test",
                                          "ks_efficiency_test",
                                          "mannwhitney_efficiency_test"])
def test_group_test_yaml(test_name, hosp_with_z):
    spec = {
        "name": test_name,
        "data": {"source": "csv", "path": hosp_with_z},
        "roles": {"dmu": "DMU",
                    "inputs": ["x_doctors", "x_beds"],
                    "outputs": ["y_outpatients", "y_inpatients"],
                    "group": "size_group"},
        "model": {"name": test_name},
    }
    res = Experiment.from_dict(spec).run()
    # All return some kind of result with statistical info
    assert isinstance(res.raw, dict)


def test_li_density_test_yaml(hosp_with_z):
    spec = {
        "name": "li",
        "data": {"source": "csv", "path": hosp_with_z},
        "roles": {"dmu": "DMU",
                    "inputs": ["x_doctors", "x_beds"],
                    "outputs": ["y_outpatients", "y_inpatients"],
                    "group": "size_group"},
        "model": {"name": "li_density_test", "B": 100},
    }
    res = Experiment.from_dict(spec).run()
    assert "p_value" in res.raw


def test_group_test_without_group_raises():
    spec = dict(HOSP_BASE); spec["name"] = "no_grp"
    spec["model"] = {"name": "banker_group_test"}
    with pytest.raises(ValueError, match="group"):
        Experiment.from_dict(spec).run()
