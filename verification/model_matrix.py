"""Declarative matrix of model configurations to verify.

Each entry expands into a list of (model_spec, scope) pairs:

* ``model_spec`` -- dictionary suitable for the ``model:`` block of an
  Experiment YAML (i.e. ``{"name": ..., "orientation": ..., ...}``)
* ``scope``      -- which kind of dataset the spec is valid for:
  ``"cross"``, ``"panel"``, ``"network"``, ``"group"``.

The verification runner takes the cross-product of these specs and the
manifest's datasets, dropping combinations that aren't applicable.

Adding a new model only requires adding a row here.
"""
from __future__ import annotations
from typing import Dict, List, Tuple, Any


# Type alias for clarity
ModelSpec = Dict[str, Any]
Scope = str   # "cross" | "panel" | "network" | "group"


# ---------------------------------------------------------------------------
# CROSS-SECTIONAL MODELS  (run on every static dataset)
# ---------------------------------------------------------------------------
#   Most radial models support input/output orientation; non-radial ones
#   typically don't. We list orientations explicitly per model.

_RADIAL_BASE: List[ModelSpec] = []
for _model in ("ccr", "bcc", "nirs", "ndrs", "fdh"):
    for _orient in ("input", "output"):
        _RADIAL_BASE.append({"name": _model, "orientation": _orient})

_NONRADIAL: List[ModelSpec] = [
    {"name": "additive"},
    {"name": "sbm",     "orientation": "non-oriented"},
    {"name": "sbm",     "orientation": "input"},
    {"name": "sbm",     "orientation": "output"},
    {"name": "ddf"},
    {"name": "russell", "orientation": "input"},
    {"name": "russell", "orientation": "output"},
    {"name": "erm",     "orientation": "input"},
    {"name": "erm",     "orientation": "output"},
]

_EXTENSIONS: List[ModelSpec] = [
    {"name": "super_efficiency", "orientation": "input"},
    {"name": "super_efficiency", "orientation": "output"},
    {"name": "super_efficiency_ap", "orientation": "input"},
    {"name": "super_efficiency_ap", "orientation": "output"},
    {"name": "super_sbm", "orientation": "input"},
    {"name": "super_sbm", "orientation": "output"},
    {"name": "cross_efficiency"},
    {"name": "game_cross_efficiency"},
    {"name": "csw_aggregate"},
    {"name": "csw_max_min"},
    {"name": "csw_compromise"},
    {"name": "dual_frontier"},
    {"name": "cone_ratio_ccr", "orientation": "input"},
]

_NEGATIVE_DATA: List[ModelSpec] = [
    # Suitable for any data; included for verification of the math
    {"name": "rdm",          "orientation": "input"},
    {"name": "rdm",          "orientation": "output"},
    {"name": "modified_sbm"},
]

_PARTIAL_FRONTIERS: List[ModelSpec] = [
    # B kept moderate -- verification just needs determinism via random_state
    {"name": "order_m",     "orientation": "input", "m": 25,
     "B": 50, "random_state": 0},
    {"name": "order_m",     "orientation": "output", "m": 25,
     "B": 50, "random_state": 0},
    {"name": "order_alpha", "orientation": "input", "alpha": 0.95},
    {"name": "order_alpha", "orientation": "output", "alpha": 0.95},
]

_CENTRALIZED: List[ModelSpec] = [
    {"name": "centralized_input"},
    {"name": "centralized_output"},
]

_BOOTSTRAP: List[ModelSpec] = [
    {"name": "simar_wilson_bootstrap", "orientation": "input",
     "B": 20, "random_state": 0},
]

_FUZZY: List[ModelSpec] = [
    {"name": "fuzzy_alpha_cut", "orientation": "input",
     "uncertainty_pct": 5, "alpha": 0.5},
]

_IMPRECISE: List[ModelSpec] = [
    {"name": "imprecise_dea", "uncertainty_pct": 5},
]


CROSS_SECTIONAL: List[ModelSpec] = (
    _RADIAL_BASE + _NONRADIAL + _EXTENSIONS + _NEGATIVE_DATA
    + _PARTIAL_FRONTIERS + _CENTRALIZED + _BOOTSTRAP + _FUZZY + _IMPRECISE
)


# ---------------------------------------------------------------------------
# PANEL MODELS  (require roles.time)
# ---------------------------------------------------------------------------
PANEL: List[ModelSpec] = [
    {"name": "malmquist"},
    {"name": "window_analysis", "model": "ccr",
     "orientation": "input", "window": 3},
    {"name": "window_analysis", "model": "bcc",
     "orientation": "input", "window": 3},
    {"name": "hicks_moorsteen", "rts": "vrs"},
    {"name": "fare_primont",    "rts": "vrs"},
]


# ---------------------------------------------------------------------------
# NETWORK / TWO-STAGE  (require roles.intermediates)
# ---------------------------------------------------------------------------
NETWORK: List[ModelSpec] = [
    {"name": "two_stage_relational"},
]


# ---------------------------------------------------------------------------
# GROUP TESTS  (require roles.group)
# ---------------------------------------------------------------------------
# These return dicts, not efficiency vectors -- baseline stores summary
GROUP: List[ModelSpec] = [
    {"name": "ks_efficiency_test"},
    {"name": "mannwhitney_efficiency_test"},
    {"name": "banker_group_test"},
]


# ---------------------------------------------------------------------------
# RTS TESTS  (don't need a group column)
# ---------------------------------------------------------------------------
RTS_TESTS: List[ModelSpec] = [
    {"name": "banker_rts_test", "orientation": "input",
     "distribution": "exponential"},
    {"name": "banker_rts_test", "orientation": "input",
     "distribution": "half-normal"},
    # NOTE: simar_wilson_rts_test omitted from baselines because it bootstraps
    # CCR + BCC every iteration -- too slow for a wide matrix. It is verified
    # separately in tests/test_dea_tests.py and tests/test_r_cross_validation.
]


def all_specs() -> List[Tuple[ModelSpec, Scope]]:
    """Flatten the whole matrix into (spec, scope) pairs."""
    out: List[Tuple[ModelSpec, Scope]] = []
    for s in CROSS_SECTIONAL:  out.append((s, "cross"))
    for s in PANEL:            out.append((s, "panel"))
    for s in NETWORK:          out.append((s, "network"))
    for s in GROUP:            out.append((s, "group"))
    for s in RTS_TESTS:        out.append((s, "cross"))   # also use static datasets
    return out


__all__ = [
    "CROSS_SECTIONAL", "PANEL", "NETWORK", "GROUP", "RTS_TESTS",
    "all_specs", "ModelSpec", "Scope",
]
