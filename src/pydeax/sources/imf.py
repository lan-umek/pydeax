"""IMF World Economic Outlook (WEO) data via the IMF Data Services SDMX API.

The IMF exposes a SDMX 2.1 endpoint for WEO and many other databases:

    https://www.imf.org/external/datamapper/api/v1/{indicator}/{countries}

For example::

    fetch_imf("NGDPDPC", ["SVN", "DEU", "FRA"])

returns GDP per capita in USD for those countries across all available years.
"""
from __future__ import annotations
from typing import List, Optional
import pandas as pd
import requests

_BASE = "https://www.imf.org/external/datamapper/api/v1"


def fetch_imf(indicator: str, countries: List[str],
              year_from: Optional[int] = None,
              year_to: Optional[int] = None,
              timeout: int = 60) -> pd.DataFrame:
    """Fetch IMF Data Mapper indicator for a list of ISO3 country codes.

    Returns long-format DataFrame with columns
    ``[country, indicator, year, value]``.
    """
    url = f"{_BASE}/{indicator}/{'/'.join(countries)}"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    js = r.json()
    if "values" not in js or indicator not in js["values"]:
        return pd.DataFrame()
    rows = []
    for ctry, years in js["values"][indicator].items():
        for y, v in years.items():
            try:
                yi = int(y)
            except ValueError:
                continue
            if year_from is not None and yi < year_from: continue
            if year_to is not None and yi > year_to: continue
            rows.append({"country": ctry, "indicator": indicator,
                          "year": yi, "value": v})
    return pd.DataFrame(rows)


def imf_indicator_index() -> pd.DataFrame:
    """Curated index of common IMF WEO indicators."""
    from ._catalogs import imf_indicator_index
    return imf_indicator_index()



__all__ = ["fetch_imf", "imf_indicator_index"]
