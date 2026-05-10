"""Built-in DEA datasets.

All loaders return :class:`pandas.DataFrame` with the DMU as the index.
Columns prefixed ``x_`` are inputs, ``y_`` are outputs, ``z_`` are
intermediates (for two-stage / network DEA).
"""

from pathlib import Path
import pandas as pd


_DATA_DIR = Path(__file__).parent / "data"


def _load(name: str, index_col: str = "DMU") -> pd.DataFrame:
    return pd.read_csv(_DATA_DIR / f"{name}.csv", index_col=index_col)


# ----- classic literature -------------------------------------------------
def load_charnes1978() -> pd.DataFrame:
    """Original CCR example (Charnes, Cooper & Rhodes 1978).
    6 DMUs, 2 inputs (capital, labour), 1 output."""
    return _load("charnes1978")


def load_charnes1981() -> pd.DataFrame:
    """Charnes, Cooper & Rhodes (1981): 12 PFT/NFT school programs.
    5 inputs (x1..x5), 3 outputs (y1..y3)."""
    return _load("charnes1981")


def load_banker1984() -> pd.DataFrame:
    """Textbook VRS example (Banker, Charnes & Cooper 1984).
    10 DMUs, 1 input, 1 output."""
    return _load("banker1984")


def load_sherman_gold_1985() -> pd.DataFrame:
    """14 US savings & loan branches.  4 inputs (FTE tellers, FTE other,
    floor area, total expense) and 4 outputs (loan applications, account
    changes, deposits, loans).  Sherman & Gold (1985)."""
    return _load("sherman_gold_1985")


# ----- realistic synthetic -----------------------------------------------
def load_hospitals() -> pd.DataFrame:
    """16 hospitals.  Inputs: doctors, beds.
    Outputs: outpatients, inpatients."""
    return _load("hospitals")


def load_banks() -> pd.DataFrame:
    """12 banks for two-stage DEA.  Inputs: deposits, labour;
    Intermediate: loans;  Output: revenue."""
    return _load("banks")


def load_universities() -> pd.DataFrame:
    """16 universities.  Inputs: academic staff, admin staff, budget (M EUR).
    Outputs: graduates, publications, grants (M EUR)."""
    return _load("universities")


def load_airlines() -> pd.DataFrame:
    """15 airlines.  Inputs: pilots, aircraft, fuel (kt).
    Outputs: passengers (M), revenue (B USD), freight (kt)."""
    return _load("airlines")


def load_insurance() -> pd.DataFrame:
    """16 insurance companies.  Inputs: employees, branches, capital (M EUR).
    Outputs: premiums, investment income, policies."""
    return _load("insurance")


def load_electricity() -> pd.DataFrame:
    """15 electricity utilities.  Inputs: capital (M EUR), labour, fuel (kt).
    Outputs: electricity (GWh), heat (TJ), CO2 emissions (kt -- undesirable)."""
    return _load("electricity")


def load_farms() -> pd.DataFrame:
    """16 farms.  Inputs: land (ha), labour (h), machinery (kEUR), fertilizer (t).
    Outputs: crop (t), livestock (t), revenue (kEUR)."""
    return _load("farms")


# ----- real-world ---------------------------------------------------------
def load_countries_eu() -> pd.DataFrame:
    """27 EU countries (curated 2022-style snapshot).

    Inputs:  capital % GDP, labour participation, R&D % GDP.
    Outputs: GDP per capita, exports % GDP, innovation index.
    Includes a 'country' column as a non-discretionary descriptor.
    """
    return _load("countries_eu")




# ----- panel data --------------------------------------------------------
def load_panel_hospitals() -> pd.DataFrame:
    """Synthetic panel dataset: 12 hospitals * 4 years (2020-2023).
    Long-format with DMU and Time columns; useful for Malmquist /
    Window / Dynamic DEA in the GUI."""
    return pd.read_csv(_DATA_DIR / "panel_hospitals.csv")


def list_datasets() -> list[str]:
    """Return available dataset names."""
    return sorted(p.stem for p in _DATA_DIR.glob("*.csv"))


__all__ = [
    "load_charnes1978", "load_charnes1981", "load_banker1984",
    "load_sherman_gold_1985",
    "load_hospitals", "load_banks", "load_universities", "load_airlines",
    "load_insurance", "load_electricity", "load_farms",
    "load_countries_eu", "load_panel_hospitals",
    "list_datasets",
]
