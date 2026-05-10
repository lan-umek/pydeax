"""
World Bank Indicators API.

Examples
--------
>>> df = fetch_worldbank("NY.GDP.PCAP.CD", countries=["DEU", "FRA", "SVN"],
...                      year_from=2018, year_to=2022)
"""

from __future__ import annotations
from typing import List, Optional
import pandas as pd
import requests

_BASE = "https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"


def fetch_worldbank(indicator: str, countries: List[str],
                    year_from: Optional[int] = None,
                    year_to: Optional[int] = None,
                    per_page: int = 20000, timeout: int = 60) -> pd.DataFrame:
    country = ";".join(countries)
    url = _BASE.format(country=country, indicator=indicator)
    params = {"format": "json", "per_page": per_page}
    if year_from is not None and year_to is not None:
        params["date"] = f"{year_from}:{year_to}"
    elif year_from is not None:
        params["date"] = f"{year_from}:{year_from}"

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    payload = r.json()
    if not isinstance(payload, list) or len(payload) < 2:
        return pd.DataFrame()
    rows = []
    for it in payload[1] or []:
        rows.append({
            "country": it["country"]["value"],
            "country_code": it["countryiso3code"],
            "indicator": it["indicator"]["id"],
            "year": int(it["date"]),
            "value": it["value"],
        })
    return pd.DataFrame(rows)



def worldbank_indicator_index() -> "pd.DataFrame":
    """Curated index of common World Bank WDI indicators."""
    from ._catalogs import worldbank_indicator_index
    return worldbank_indicator_index()


__all__ = ["fetch_worldbank", "worldbank_indicator_index"]
