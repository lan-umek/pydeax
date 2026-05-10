"""Tests for Phase 1 of the YAML experiment system.

Covers panel models (malmquist, hicks_moorsteen, fare_primont,
window_analysis, dynamic_dea, dynamic_sbm), multi-stage (two_stage,
three_stage), and fuzzy/bootstrap models that need special handling
beyond the simple X, Y signature."""
import pytest
import numpy as np

from pydeax.experiment import Experiment


# ---------- panel models
PANEL_BASE = {
    "data":  {"source": "builtin", "name": "panel_hospitals"},
    "roles": {"dmu": "DMU", "time": "Time",
                "inputs":  ["x_doctors", "x_beds"],
                "outputs": ["y_outpatients", "y_inpatients"]},
}

PANEL_BASE_INT = dict(PANEL_BASE)
PANEL_BASE_INT["roles"] = dict(PANEL_BASE["roles"])
PANEL_BASE_INT["roles"]["intermediates"] = ["y_inpatients"]


@pytest.mark.parametrize("model_name,base,extra", [
    ("malmquist",       PANEL_BASE,     {}),
    ("hicks_moorsteen", PANEL_BASE,     {"rts": "vrs"}),
    ("fare_primont",    PANEL_BASE,     {"rts": "crs"}),
    ("window_analysis", PANEL_BASE,     {"window": 2, "model": "ccr",
                                          "orientation": "input"}),
    ("dynamic_dea",     PANEL_BASE_INT, {"orientation": "input"}),
    ("dynamic_sbm",     PANEL_BASE_INT, {"carry_type": "free",
                                          "rts": "vrs"}),
])
def test_panel_model_runs_via_yaml(model_name, base, extra):
    spec = dict(base); spec["model"] = {"name": model_name, **extra}
    spec["name"] = f"test {model_name}"
    res = Experiment.from_dict(spec).run()
    # All return DEAResult-like with efficiency vector or MalmquistResult
    if model_name == "malmquist":
        # MalmquistResult has .mi matrix instead of .efficiency
        assert hasattr(res.raw, "mi")
        assert res.raw.mi.shape[0] == 12  # 12 hospitals
    else:
        assert res.efficiency is not None
        assert len(res.efficiency) == 12


# ---------- multi-stage
def test_two_stage_runs_via_yaml():
    spec = {
        "name": "test two_stage",
        "data": {"source": "builtin", "name": "banks"},
        "roles": {"dmu": "DMU",
                    "inputs": ["x_deposits", "x_labour"],
                    "outputs": ["y_revenue"],
                    "intermediates": ["z_loans"]},
        "model": {"name": "two_stage_relational"},
    }
    res = Experiment.from_dict(spec).run()
    assert res.efficiency is not None


def test_three_stage_runs_via_yaml():
    spec = {
        "name": "test three_stage",
        "data": {"source": "builtin", "name": "banks"},
        "roles": {"dmu": "DMU",
                    "inputs": ["x_deposits", "x_labour"],
                    "outputs": ["y_revenue"],
                    "intermediates": ["z_loans"]},
        "model": {"name": "three_stage", "orientation": "input"},
    }
    res = Experiment.from_dict(spec).run()
    assert res.efficiency is not None


# ---------- fuzzy
def test_fuzzy_alpha_cut_runs_via_yaml():
    spec = {
        "name": "test fuzzy",
        "data": {"source": "builtin", "name": "hospitals"},
        "roles": {"dmu": "DMU",
                    "inputs":  ["x_doctors", "x_beds"],
                    "outputs": ["y_outpatients", "y_inpatients"]},
        "model": {"name": "fuzzy_alpha_cut",
                    "alpha": 0.5,
                    "uncertainty_pct": 5,
                    "orientation": "input"},
    }
    res = Experiment.from_dict(spec).run()
    assert res.efficiency is not None
    assert len(res.efficiency) == 16


def test_fuzzy_alpha_extreme_uncertainty():
    """Higher uncertainty should still produce finite scores."""
    spec = {
        "name": "test fuzzy 20pct",
        "data": {"source": "builtin", "name": "hospitals"},
        "roles": {"dmu": "DMU",
                    "inputs":  ["x_doctors", "x_beds"],
                    "outputs": ["y_outpatients", "y_inpatients"]},
        "model": {"name": "fuzzy_alpha_cut",
                    "alpha": 0.95,
                    "uncertainty_pct": 20,
                    "orientation": "input"},
    }
    res = Experiment.from_dict(spec).run()
    assert np.isfinite(res.efficiency.values).any()


# ---------- bootstrap
def test_simar_wilson_bootstrap_runs_via_yaml():
    spec = {
        "name": "test bootstrap",
        "data": {"source": "builtin", "name": "hospitals"},
        "roles": {"dmu": "DMU",
                    "inputs":  ["x_doctors", "x_beds"],
                    "outputs": ["y_outpatients", "y_inpatients"]},
        "model": {"name": "simar_wilson_bootstrap",
                    "B": 30, "orientation": "input"},
    }
    res = Experiment.from_dict(spec).run()
    assert res.efficiency is not None
    assert len(res.efficiency) == 16


# ---------- error handling
def test_panel_without_time_raises():
    spec = {
        "name": "missing time",
        "data":  {"source": "builtin", "name": "hospitals"},
        "roles": {"dmu": "DMU",
                    "inputs":  ["x_doctors"],
                    "outputs": ["y_outpatients"]},
        "model": {"name": "malmquist"},
    }
    with pytest.raises(ValueError, match="roles.time"):
        Experiment.from_dict(spec).run()


def test_two_stage_without_intermediates_raises():
    spec = {
        "name": "missing intermediates",
        "data":  {"source": "builtin", "name": "banks"},
        "roles": {"dmu": "DMU",
                    "inputs":  ["x_deposits"],
                    "outputs": ["y_revenue"]},
        "model": {"name": "two_stage_relational"},
    }
    with pytest.raises(ValueError, match="intermediates"):
        Experiment.from_dict(spec).run()


def test_three_stage_without_intermediates_raises():
    spec = {
        "name": "missing intermediates",
        "data":  {"source": "builtin", "name": "banks"},
        "roles": {"dmu": "DMU",
                    "inputs":  ["x_deposits"],
                    "outputs": ["y_revenue"]},
        "model": {"name": "three_stage"},
    }
    with pytest.raises(ValueError, match="intermediates"):
        Experiment.from_dict(spec).run()
