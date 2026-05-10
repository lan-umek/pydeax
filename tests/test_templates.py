"""Tests for industry templates."""
import pytest
import pandas as pd

from pydeax.templates import (list_templates, get_template,
                                 ALL_TEMPLATES, IndustryTemplate)
from pydeax import Experiment


def test_list_templates():
    names = list_templates()
    assert len(names) == 6
    assert set(names) == {"banking", "hospital", "university",
                           "utilities", "government", "insurance"}


def test_get_unknown_raises():
    with pytest.raises(KeyError, match="unknown template"):
        get_template("space_program")


@pytest.mark.parametrize("name", list_templates())
def test_template_loads_sample(name):
    t = get_template(name)
    df = t.load_sample()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    # All declared inputs / outputs are real columns
    for c in t.inputs + t.outputs + t.intermediates:
        assert c in df.columns, f"{name}: column {c!r} missing"


@pytest.mark.parametrize("name", list_templates())
def test_template_to_yaml_runs(name):
    """Each template's experiment dict must execute via Experiment.run()."""
    t = get_template(name)
    exp = Experiment.from_dict(t.to_experiment_dict())
    res = exp.run()
    if res.efficiency is not None:
        assert len(res.efficiency) > 0


def test_template_to_yaml_string():
    t = get_template("hospital")
    yaml_str = t.to_yaml()
    assert "hospital_template" in yaml_str
    assert "x_doctors" in yaml_str
    assert "y_outpatients" in yaml_str


def test_template_dataclass_fields():
    """Defensive: every template has at least the required fields."""
    for name, t in ALL_TEMPLATES.items():
        assert isinstance(t, IndustryTemplate)
        assert t.name == name
        assert len(t.title) > 0
        assert len(t.description) > 50  # non-trivial
        assert len(t.reference) > 30
        assert len(t.inputs) >= 1
        assert len(t.outputs) >= 1
        assert t.suggested_model in {"ccr", "bcc", "nirs", "ndrs", "fdh",
                                       "additive", "sbm", "ddf",
                                       "super_efficiency", "super_sbm",
                                       "cross_efficiency"}
        assert t.suggested_orientation in {"input", "output", "non-oriented"}
        assert t.suggested_rts in {"crs", "vrs", "nirs", "ndrs"}
