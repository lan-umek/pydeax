"""Declarative manifest of bundled datasets and the roles their columns play.

For every shipped dataset we list:
* ``inputs``  - input column names
* ``outputs`` - output column names
* ``intermediates`` - (optional) intermediate columns for two-stage / network DEA
* ``time``    - (optional) time column for panel models
* ``group``   - (optional) categorical column splitting DMUs into 2 groups
* ``has_negatives`` - whether the dataset contains negative values somewhere in
  X or Y (forbids classic CCR/BCC; suitable for RDM / modified_sbm)
* ``has_undesirable`` - whether one of the outputs is an undesirable (CO2 etc.)

This central dictionary is the single source of truth for the verification
harness so that adding a new dataset only needs ONE manifest edit.
"""
from __future__ import annotations
from typing import Dict, List, Optional, TypedDict


class DatasetSpec(TypedDict, total=False):
    inputs: List[str]
    outputs: List[str]
    intermediates: List[str]
    time: Optional[str]
    group: Optional[str]
    n_dmus: int          # informational
    has_negatives: bool
    has_undesirable: bool
    notes: str


MANIFEST: Dict[str, DatasetSpec] = {
    # ------------------------------------------------------------------
    # Classical literature datasets
    # ------------------------------------------------------------------
    "charnes1978": {
        "inputs":  ["x1_capital", "x2_labour"],
        "outputs": ["y1_output"],
        "n_dmus":  6,
        "notes":   "Original CCR (Charnes-Cooper-Rhodes 1978).",
    },
    "charnes1981": {
        "inputs":  ["x1", "x2", "x3", "x4", "x5"],
        "outputs": ["y1", "y2", "y3"],
        "group":   "group",   # PFT vs NFT schools
        "n_dmus":  12,
        "notes":   "Charnes-Cooper-Rhodes 1981 Program Follow-Through.",
    },
    "banker1984": {
        "inputs":  ["x"],
        "outputs": ["y"],
        "n_dmus":  10,
        "notes":   "Textbook VRS example (Banker-Charnes-Cooper 1984).",
    },
    "sherman_gold_1985": {
        "inputs":  ["x_FTE_tellers", "x_FTE_other",
                     "x_floor_area", "x_total_expense"],
        "outputs": ["y_loan_apps", "y_account_changes",
                     "y_deposits",  "y_loans"],
        "n_dmus":  14,
        "notes":   "Sherman-Gold 1985 savings & loan branches.",
    },

    # ------------------------------------------------------------------
    # Realistic synthetic
    # ------------------------------------------------------------------
    "hospitals": {
        "inputs":  ["x_doctors", "x_beds"],
        "outputs": ["y_outpatients", "y_inpatients"],
        "n_dmus":  16,
    },
    "banks": {
        "inputs":         ["x_deposits", "x_labour"],
        "outputs":        ["y_revenue"],
        "intermediates":  ["z_loans"],
        "n_dmus":         12,
        "notes":          "Two-stage: deposits/labour -> loans -> revenue.",
    },
    "universities": {
        "inputs":  ["x_academic_staff", "x_admin_staff", "x_budget_meur"],
        "outputs": ["y_graduates", "y_publications", "y_grants_meur"],
        "n_dmus":  16,
    },
    "airlines": {
        "inputs":  ["x_pilots", "x_aircraft", "x_fuel_kt"],
        "outputs": ["y_pax_millions", "y_revenue_busd", "y_freight_kt"],
        "n_dmus":  15,
    },
    "insurance": {
        "inputs":  ["x_employees", "x_branches", "x_capital_meur"],
        "outputs": ["y_premiums_meur", "y_invest_income_meur",
                     "y_policies_k"],
        "n_dmus":  16,
    },
    "electricity": {
        "inputs":  ["x_capital_meur", "x_labour", "x_fuel_kt"],
        "outputs": ["y_electricity_gwh", "y_heat_tj"],
        "n_dmus":  15,
        "has_undesirable": True,
        "notes":   "y_co2_kt is undesirable; treated separately.",
    },
    "farms": {
        "inputs":  ["x_land_ha", "x_labour_hours",
                     "x_machinery_keur", "x_fertilizer_t"],
        "outputs": ["y_crop_t", "y_livestock_t", "y_revenue_keur"],
        "n_dmus":  16,
    },

    # ------------------------------------------------------------------
    # Real-world
    # ------------------------------------------------------------------
    "countries_eu": {
        "inputs":  ["x_capital_pct_gdp", "x_labour_pct_pop", "x_rd_pct_gdp"],
        "outputs": ["y_gdp_per_capita_kusd", "y_export_pct_gdp",
                     "y_innovation_index"],
        "n_dmus":  27,
    },

    # ------------------------------------------------------------------
    # Panel
    # ------------------------------------------------------------------
    "panel_hospitals": {
        "inputs":  ["x_doctors", "x_beds"],
        "outputs": ["y_outpatients", "y_inpatients"],
        "time":    "Time",
        "n_dmus":  12,
        "notes":   "12 hospitals x 4 years (2020-2023).",
    },
}


def list_datasets() -> List[str]:
    """All dataset names declared in the manifest."""
    return sorted(MANIFEST.keys())


def cross_section_datasets() -> List[str]:
    """Datasets that are NOT panel (suitable for static DEA)."""
    return [n for n, s in MANIFEST.items() if not s.get("time")]


def panel_datasets() -> List[str]:
    """Datasets with a time column (suitable for Malmquist / window / dynamic)."""
    return [n for n, s in MANIFEST.items() if s.get("time")]


def datasets_with_intermediates() -> List[str]:
    """Datasets suitable for two-stage / network models."""
    return [n for n, s in MANIFEST.items() if s.get("intermediates")]


def datasets_with_group() -> List[str]:
    """Datasets suitable for group / two-sample tests."""
    return [n for n, s in MANIFEST.items() if s.get("group")]


__all__ = [
    "MANIFEST", "list_datasets", "cross_section_datasets",
    "panel_datasets", "datasets_with_intermediates",
    "datasets_with_group",
]
