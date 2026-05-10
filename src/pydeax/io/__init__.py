"""Extended data I/O: Stata, SAS, SPSS, SQL, OurWorldInData.

These functions are intentionally small wrappers around third-party
libraries so pydeax stays installable without them. Each function
raises a clear ImportError with the right ``pip install`` command if
the optional dependency is missing.

Read functions all return a pandas DataFrame.

Functions:
    read_stata    -- .dta files
    read_sas      -- .sas7bdat files
    read_spss     -- .sav files
    write_stata   -- write to .dta
    read_sql      -- SQL query via sqlalchemy
    fetch_owid    -- Our World in Data CSV by indicator slug
"""
from __future__ import annotations
from typing import Optional, Dict, Any
import os
import pandas as pd


# ---------------------------------------------------------------------------
# Stata / SAS / SPSS via pyreadstat
# ---------------------------------------------------------------------------
def _require_pyreadstat():
    try:
        import pyreadstat
        return pyreadstat
    except ImportError as e:
        raise ImportError(
            "Reading Stata / SAS / SPSS files requires pyreadstat. "
            "Install with: pip install pyreadstat"
        ) from e


def read_stata(path: str, *,
                 columns: Optional[list] = None,
                 keep_value_labels: bool = False) -> pd.DataFrame:
    """Read a Stata ``.dta`` file (versions 8-18).

    Uses pyreadstat for speed and full label support, falling back to
    pandas for old Stata versions if pyreadstat fails.

    Parameters
    ----------
    path : str
    columns : list of str, optional
        Restrict to these columns (faster on big files).
    keep_value_labels : bool
        If True, decode value labels (e.g. 1 -> "Male"). Default False
        keeps numeric codes.
    """
    try:
        ps = _require_pyreadstat()
        df, meta = ps.read_dta(path, usecols=columns,
                                  apply_value_formats=keep_value_labels)
        return df
    except (ImportError, Exception):
        # pandas fallback (slower, but always available)
        return pd.read_stata(path, columns=columns,
                                convert_categoricals=keep_value_labels)


def write_stata(df: pd.DataFrame, path: str, *,
                  version: int = 117) -> None:
    """Write a DataFrame to Stata ``.dta``."""
    df.to_stata(path, version=version)


def read_sas(path: str, *,
                columns: Optional[list] = None) -> pd.DataFrame:
    """Read a SAS ``.sas7bdat`` file via pyreadstat."""
    ps = _require_pyreadstat()
    df, meta = ps.read_sas7bdat(path, usecols=columns)
    return df


def read_spss(path: str, *,
                columns: Optional[list] = None,
                keep_value_labels: bool = False) -> pd.DataFrame:
    """Read an SPSS ``.sav`` file via pyreadstat."""
    ps = _require_pyreadstat()
    df, meta = ps.read_sav(path, usecols=columns,
                              apply_value_formats=keep_value_labels)
    return df


# ---------------------------------------------------------------------------
# SQL via sqlalchemy
# ---------------------------------------------------------------------------
def _require_sqlalchemy():
    try:
        import sqlalchemy
        return sqlalchemy
    except ImportError as e:
        raise ImportError(
            "SQL queries require SQLAlchemy. "
            "Install with: pip install sqlalchemy"
        ) from e


def read_sql(query: str, connection_string: str, *,
                params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Run a SQL query and return the result as a DataFrame.

    ``connection_string``: an SQLAlchemy URL.  Examples:

    * ``sqlite:///mydata.db``
    * ``postgresql+psycopg2://user:pw@localhost/mydb``
    * ``mysql+pymysql://user:pw@host/db``
    * ``mssql+pyodbc://user:pw@dsn``
    * ``snowflake://user:pw@account/db/schema``

    The relevant DBAPI driver (``psycopg2``, ``pymysql``, ``pyodbc``,
    ``snowflake-sqlalchemy`` ...) must be installed separately.
    """
    sa = _require_sqlalchemy()
    engine = sa.create_engine(connection_string)
    return pd.read_sql_query(query, engine, params=params)


# ---------------------------------------------------------------------------
# Our World in Data
# ---------------------------------------------------------------------------
_OWID_BASE = "https://ourworldindata.org/grapher"


def fetch_owid(slug: str, *,
                  countries: Optional[list] = None,
                  year_from: Optional[int] = None,
                  year_to: Optional[int] = None,
                  timeout: float = 30.0) -> pd.DataFrame:
    """Fetch an OurWorldInData chart's underlying data as a DataFrame.

    OWID charts are addressed by their *slug* (the URL fragment after
    ``/grapher/``). For example, the GDP-per-capita chart at
    https://ourworldindata.org/grapher/gdp-per-capita-worldbank
    has slug ``gdp-per-capita-worldbank``.

    Returns a long-format DataFrame with columns ``Entity``, ``Code``,
    ``Year`` and one or more value columns. Apply ``countries`` and
    year-range filters in pandas after the fetch.

    Parameters
    ----------
    slug : str
        OWID chart slug.
    countries : list of str, optional
        ISO-3 codes to keep (e.g. ['USA', 'DEU']). If None, all kept.
    year_from, year_to : int, optional
        Year filter inclusive.
    """
    import requests
    url = f"{_OWID_BASE}/{slug}.csv"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    from io import StringIO
    df = pd.read_csv(StringIO(r.text))
    if countries is not None:
        if "Code" in df.columns:
            df = df[df["Code"].isin(countries)]
        elif "Entity" in df.columns:
            df = df[df["Entity"].isin(countries)]
    year_col = next((c for c in ("Year", "year") if c in df.columns), None)
    if year_col:
        if year_from is not None:
            df = df[df[year_col] >= int(year_from)]
        if year_to is not None:
            df = df[df[year_col] <= int(year_to)]
    return df.reset_index(drop=True)


def owid_indicator_index() -> pd.DataFrame:
    """Curated list of common OurWorldInData chart slugs useful for DEA.

    Each row: ``code`` (slug) | ``description`` | ``theme`` | ``sign``.
    """
    rows = [
        # Economy
        ("Economy / GDP",        "gdp-per-capita-worldbank",
            "GDP per capita, World Bank ($2017 PPP)", "positive"),
        ("Economy / GDP",        "gross-domestic-product",
            "GDP, total ($2017 PPP)", "positive"),
        ("Economy / GDP",        "gdp-per-capita-growth",
            "GDP per capita growth (annual %)", "signed"),
        # Demographics
        ("Demographics",         "population",
            "Population, total", "positive"),
        ("Demographics",         "life-expectancy",
            "Life expectancy at birth (years)", "positive"),
        ("Demographics",         "fertility-rate-complete-gapminder",
            "Fertility rate (live births per woman)", "nonneg"),
        # Health
        ("Health",               "physicians-per-1000-people",
            "Physicians (per 1000 people)", "nonneg"),
        ("Health",               "hospital-beds-per-1000-people",
            "Hospital beds (per 1000 people)", "nonneg"),
        ("Health",               "share-of-government-expenditure-on-healthcare",
            "Govt spending on healthcare (% of total govt spending)",
            "nonneg"),
        # Education
        ("Education",            "share-of-the-population-with-completed-tertiary-education",
            "Share of population with tertiary education (%)", "nonneg"),
        ("Education",            "education-spending-as-share-of-gdp",
            "Govt spending on education (% GDP)", "nonneg"),
        # Environment
        ("Environment & energy", "co-emissions-per-capita",
            "CO2 emissions per capita (tonnes)", "nonneg"),
        ("Environment & energy", "share-electricity-renewables",
            "Share of electricity from renewables (%)", "nonneg"),
        ("Environment & energy", "primary-energy-consumption-per-capita",
            "Primary energy use per capita (kWh)", "positive"),
        # Innovation
        ("Innovation",           "research-spending-gdp",
            "R&D expenditure (% GDP)", "nonneg"),
        ("Innovation",           "patent-applications-per-million",
            "Patent applications (per million people)", "nonneg"),
    ]
    return pd.DataFrame(rows, columns=["theme", "code", "description", "sign"])


__all__ = [
    "read_stata", "write_stata", "read_sas", "read_spss",
    "read_sql", "fetch_owid", "owid_indicator_index",
]
