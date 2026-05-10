"""Regression tests: replicate published DEA studies via experiment YAMLs.

For each YAML in ``examples/experiments/`` there's a sibling
``expected/<stem>_expected.csv`` produced by the canonical run. This
test re-runs each experiment and verifies the efficiency column matches
the expected CSV within a tight tolerance. If the algorithms drift,
these tests fail loudly.

The CSVs are *not* the original-paper numbers (those would come from a
separate cross-validation against R/MaxDEA results); they're pydeax's
own ground-truth baseline that protects against silent regressions.
"""
from pathlib import Path
import pytest

from pydeax import Experiment


REPO_DIR = Path(__file__).parent.parent / "examples" / "experiments"
EXPECTED_DIR = REPO_DIR / "expected"

YAML_FILES = sorted(REPO_DIR.glob("*.yaml"))


@pytest.mark.parametrize("yaml_path",
                          YAML_FILES,
                          ids=[p.stem for p in YAML_FILES])
def test_paper_replication_matches_baseline(yaml_path, tmp_path):
    """Each shipped YAML reproduces its committed expected_efficiency CSV
    to machine precision. Skips models that don't return a per-DMU
    efficiency vector (e.g. Malmquist, which yields a productivity
    matrix instead)."""
    expected = EXPECTED_DIR / (yaml_path.stem + "_expected.csv")
    if not expected.exists():
        pytest.skip(f"no expected baseline for {yaml_path.stem} "
                     "(model has no per-DMU efficiency vector)")
    exp = Experiment.from_yaml(str(yaml_path))
    res = exp.run()
    if res.efficiency is None:
        pytest.skip(f"{yaml_path.stem}: model returns no efficiency vector")
    cmp = exp.verify_against(str(expected), atol=1e-9)
    assert cmp["passed"], (
        f"{yaml_path.stem}: max diff {cmp['max_abs_diff']:.3e} "
        f"exceeds tolerance {cmp['tolerance']:.0e}"
    )


def test_at_least_three_replications_present():
    """Defensive: ensure the example folder isn't accidentally empty."""
    assert len(YAML_FILES) >= 3


def test_each_yaml_has_expected_csv():
    """Every example YAML has a matching expected CSV - except those
    using models that don't produce a per-DMU efficiency vector
    (Malmquist-style productivity indices). Run
    examples/experiments/_regenerate_expected.py to refresh.
    """
    NO_EFF_MODELS = {
        # productivity indices that return matrices, not per-DMU eff
        "malmquist",
        # advanced models that return planning dicts, not eff vectors
        "inverse_input_change", "inverse_output_change",
        "inverse_target_outputs",
        "centralized_input", "centralized_output",
        "goal_programming_dea", "goal_programming_dea_panel",
        "imprecise_dea",
        # hypothesis tests return p-values, not eff vectors
        "banker_rts_test", "simar_wilson_rts_test",
        "banker_group_test", "ks_efficiency_test",
        "mannwhitney_efficiency_test", "li_density_test",
    }
    import yaml as _yaml
    missing = []
    for y in YAML_FILES:
        with open(y) as f:
            spec = _yaml.safe_load(f)
        if spec.get("model", {}).get("name") in NO_EFF_MODELS:
            continue
        if not (EXPECTED_DIR / (y.stem + "_expected.csv")).exists():
            missing.append(y.stem)
    assert not missing, f"missing expected CSVs for: {missing}"
