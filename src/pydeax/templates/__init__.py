"""Domain-specific DEA templates.

Each template bundles:
* a recommended set of input / output / intermediate variables
  drawn from a specific stream of the DEA literature;
* a sensible default model + RTS + orientation for that domain;
* a reference to the seminal paper(s);
* a sample dataset bundled with pydeax that fits the schema.

The point is to drop the analyst into a working, citable analysis in
one click. Templates are surfaced in the GUI under
``File -> Industry templates...`` and via :func:`list_templates` /
:func:`get_template` from the Python API.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
import pandas as pd


@dataclass
class IndustryTemplate:
    """Container for one industry-specific DEA recipe."""

    name: str                    # short id, e.g. "banking"
    title: str                   # GUI-friendly title
    domain: str                  # one of: finance, health, education, ...
    description: str             # one-paragraph explainer
    reference: str               # APA-style citation
    sample_dataset: str          # name of bundled dataset (load_<sample>)
    inputs: List[str]            # column names from the sample
    outputs: List[str]
    intermediates: List[str] = field(default_factory=list)
    suggested_model: str = "bcc"          # one of pydeax model names
    suggested_orientation: str = "input"  # input / output / non-oriented
    suggested_rts: str = "vrs"            # crs / vrs / nirs / ndrs
    notes: str = ""

    # ---------- helpers
    def load_sample(self) -> pd.DataFrame:
        """Return the bundled sample dataset as a DataFrame."""
        from .. import datasets as _ds
        loader = getattr(_ds, f"load_{self.sample_dataset}", None)
        if loader is None:
            raise ValueError(f"unknown sample dataset {self.sample_dataset!r}")
        return loader().reset_index()

    def to_experiment_dict(self) -> Dict[str, Any]:
        """Return a ready-to-use :class:`Experiment` spec dict."""
        roles = {
            "dmu": "DMU",
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
        }
        if self.intermediates:
            roles["intermediates"] = list(self.intermediates)
        return {
            "name":        f"{self.name}_template",
            "description": self.description,
            "data":        {"source": "builtin", "name": self.sample_dataset},
            "roles":       roles,
            "model":       {"name": self.suggested_model,
                              "orientation": self.suggested_orientation,
                              "rts": self.suggested_rts},
            "output":      {"format": "csv",
                              "path": f"results/{self.name}_template.csv"},
        }

    def to_yaml(self) -> str:
        """Render :meth:`to_experiment_dict` as YAML text."""
        try:
            import yaml
        except ImportError as e:
            raise ImportError("pyyaml required for to_yaml()") from e
        return yaml.safe_dump(self.to_experiment_dict(), sort_keys=False)


# ===========================================================================
# Templates
# ===========================================================================

BANKING_TEMPLATE = IndustryTemplate(
    name="banking",
    title="Bank-branch / commercial-bank efficiency",
    domain="finance",
    description=(
        "Production approach to commercial banking: branches transform "
        "deposits, labour and floor space (inputs) into loans, account "
        "transactions and deposit balances (outputs). The classic "
        "framework dates back to Sherman & Gold (1985) and was further "
        "developed by Berger & Humphrey (1997). CCR / SBM are the "
        "workhorses; VRS only when branch sizes vary substantially."
    ),
    reference=(
        "Sherman, H. D. & Gold, F. (1985). Bank branch operating "
        "efficiency: Evaluation with DEA. Journal of Banking and "
        "Finance, 9, 297-315.  Also: Berger, A. N. & Humphrey, D. B. "
        "(1997). Efficiency of financial institutions: International "
        "survey and directions for future research. EJOR, 98, 175-212."
    ),
    sample_dataset="sherman_gold_1985",
    inputs=["x_FTE_tellers", "x_FTE_other", "x_floor_area",
            "x_total_expense"],
    outputs=["y_loan_apps", "y_account_changes", "y_deposits", "y_loans"],
    suggested_model="ccr",
    suggested_orientation="input",
    suggested_rts="crs",
    notes="The 14-branch Sherman-Gold dataset is the de-facto banking "
          "DEA benchmark.",
)


HOSPITAL_TEMPLATE = IndustryTemplate(
    name="hospital",
    title="Hospital efficiency",
    domain="health",
    description=(
        "Hospital production: physical capacity (beds), human capital "
        "(doctors, nurses) and operating budget transform into patient "
        "throughput (outpatients, inpatients, surgeries) and quality "
        "outcomes. SBM-VRS is recommended because hospital sizes vary "
        "and slack interpretation matters for management. Mortality / "
        "readmission rates can be added as undesirable outputs."
    ),
    reference=(
        "Hollingsworth, B. (2008). The measurement of efficiency and "
        "productivity of health care delivery. Health Economics 17, "
        "1107-1128. Comprehensive review with 317 hospital DEA studies."
    ),
    sample_dataset="hospitals",
    inputs=["x_doctors", "x_beds"],
    outputs=["y_outpatients", "y_inpatients"],
    suggested_model="sbm",
    suggested_orientation="input",
    suggested_rts="vrs",
    notes="Default sample is the bundled 16-hospital dataset. For "
          "real studies you typically need staffing data per shift, "
          "case-mix adjustment, and mortality as undesirable output.",
)


UNIVERSITY_TEMPLATE = IndustryTemplate(
    name="university",
    title="University / higher-education efficiency",
    domain="education",
    description=(
        "Universities transform academic staff, administrative staff "
        "and budget into research output (publications, citations, "
        "grants) and teaching output (graduates, doctoral completions). "
        "Output-oriented BCC is standard because budgets are politically "
        "constrained while output expansion is the policy target. "
        "Johnes (2006) is the modern benchmark study."
    ),
    reference=(
        "Johnes, J. (2006). DEA and its application to the measurement "
        "of efficiency in higher education. Economics of Education "
        "Review 25, 273-288."
    ),
    sample_dataset="universities",
    inputs=["x_academic_staff", "x_admin_staff", "x_budget_meur"],
    outputs=["y_graduates", "y_publications", "y_grants_meur"],
    suggested_model="bcc",
    suggested_orientation="output",
    suggested_rts="vrs",
    notes="Many studies add postgraduate completions and citation "
          "counts. Citations should be field-normalised (e.g. SNIP).",
)


UTILITIES_TEMPLATE = IndustryTemplate(
    name="utilities",
    title="Electricity / utilities efficiency",
    domain="energy",
    description=(
        "Power generators / distributors transform capital (plant), "
        "labour and fuel into electricity (and possibly heat). CO2 "
        "emissions are an undesirable output and should be modelled "
        "with the Seiford-Zhu approach (pydeax: undesirable_sz) or "
        "as an input. CCR-input is appropriate where the regulator "
        "fixes prices and providers cannot freely scale output."
    ),
    reference=(
        "Berg, S. (2010). Water Utility Benchmarking: Measurement, "
        "Methodologies, and Performance Incentives. IWA Publishing. "
        "Also: Sueyoshi, T. & Goto, M. (2018). Environmental "
        "Assessment on Energy and Sustainability by DEA. Wiley."
    ),
    sample_dataset="electricity",
    inputs=["x_capital_meur", "x_labour", "x_fuel_kt"],
    outputs=["y_electricity_gwh"],
    suggested_model="ccr",
    suggested_orientation="input",
    suggested_rts="crs",
    notes="The bundled sample includes y_co2_kt as a column. To use "
          "it as an undesirable output, switch model to undesirable_sz "
          "and add it to outputs (with appropriate sign treatment).",
)


GOVERNMENT_TEMPLATE = IndustryTemplate(
    name="government",
    title="Government / public-sector efficiency",
    domain="public",
    description=(
        "Country-level public-sector performance: government spending "
        "and labour translate into public outcomes (life expectancy, "
        "literacy, infrastructure quality, GDP per capita). Afonso, "
        "Schuknecht & Tanzi (2005) pioneered cross-country DEA of "
        "public spending. Output-oriented BCC accounts for population "
        "scale variation."
    ),
    reference=(
        "Afonso, A., Schuknecht, L. & Tanzi, V. (2005). Public sector "
        "efficiency: An international comparison. Public Choice, 123, "
        "321-347."
    ),
    sample_dataset="countries_eu",
    inputs=["x_capital_pct_gdp", "x_labour_pct_pop"],
    outputs=["y_gdp_per_capita_kusd", "y_export_pct_gdp",
             "y_innovation_index"],
    suggested_model="bcc",
    suggested_orientation="output",
    suggested_rts="vrs",
    notes="Use 'country' as DMU column. Real cross-country studies "
          "typically add health / education indices and adjust for "
          "non-discretionary environmental variables (Banker-Morey).",
)


INSURANCE_TEMPLATE = IndustryTemplate(
    name="insurance",
    title="Insurance company efficiency",
    domain="finance",
    description=(
        "Insurers transform labour, capital and infrastructure (branches) "
        "into premium income, investment returns and policy counts. "
        "Cummins & Weiss (2013) is the canonical insurance DEA review. "
        "Slack-based measure works well because of large size variation "
        "and multiple heterogeneous outputs."
    ),
    reference=(
        "Cummins, J. D. & Weiss, M. A. (2013). Analyzing firm "
        "performance in the insurance industry using frontier "
        "efficiency methods. In: Handbook of Insurance, 2nd ed., "
        "Springer, 795-861."
    ),
    sample_dataset="insurance",
    inputs=["x_employees", "x_branches", "x_capital_meur"],
    outputs=["y_premiums_meur", "y_invest_income_meur", "y_policies_k"],
    suggested_model="sbm",
    suggested_orientation="non-oriented",
    suggested_rts="vrs",
    notes="Investment income and PV of losses are sensitive to "
          "valuation conventions; report robustness with different "
          "deflators if used in publication.",
)


ALL_TEMPLATES: Dict[str, IndustryTemplate] = {
    t.name: t for t in (
        BANKING_TEMPLATE, HOSPITAL_TEMPLATE, UNIVERSITY_TEMPLATE,
        UTILITIES_TEMPLATE, GOVERNMENT_TEMPLATE, INSURANCE_TEMPLATE,
    )
}


def list_templates() -> List[str]:
    """Return all available template names."""
    return list(ALL_TEMPLATES.keys())


def get_template(name: str) -> IndustryTemplate:
    """Retrieve a template by name."""
    if name not in ALL_TEMPLATES:
        raise KeyError(f"unknown template {name!r}; available: "
                          f"{list_templates()}")
    return ALL_TEMPLATES[name]


__all__ = [
    "IndustryTemplate", "ALL_TEMPLATES",
    "list_templates", "get_template",
    "BANKING_TEMPLATE", "HOSPITAL_TEMPLATE", "UNIVERSITY_TEMPLATE",
    "UTILITIES_TEMPLATE", "GOVERNMENT_TEMPLATE", "INSURANCE_TEMPLATE",
]
