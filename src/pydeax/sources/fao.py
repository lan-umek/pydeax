"""FAOSTAT - food & agriculture statistics, free REST API.

Base: https://fenixservices.fao.org/faostat/api/v1/en/

Example::
    fetch_fao("QCL", ["SVN", "DEU"], element="5510", item="1717",
               year_from=2018, year_to=2022)  # Wheat production
"""
from __future__ import annotations
from typing import List, Optional
import pandas as pd
import requests

_BASE = "https://fenixservices.fao.org/faostat/api/v1/en/data"


def fetch_fao(domain: str, area: List[str], *,
              element: Optional[str] = None,
              item: Optional[str] = None,
              year_from: Optional[int] = None,
              year_to: Optional[int] = None,
              timeout: int = 90) -> pd.DataFrame:
    """Fetch FAOSTAT data.

    Parameters
    ----------
    domain : str  e.g. ``"QCL"`` (Crops and livestock), ``"FBS"`` (Food balance).
    area : list[str] ISO3 country codes.
    element / item : str, optional - FAO codes for the metric / commodity.
    """
    params = {
        "area": ",".join(area),
        "format": "json",
        "show_codes": "true",
        "show_unit": "true",
    }
    if element: params["element"] = element
    if item:    params["item"] = item
    if year_from and year_to:
        params["year"] = ",".join(str(y) for y in range(year_from, year_to + 1))
    elif year_from:
        params["year"] = str(year_from)
    url = f"{_BASE}/{domain}"
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    js = r.json()
    rows = js.get("data", [])
    return pd.DataFrame(rows)


def fao_domain_index() -> pd.DataFrame:
    """Curated FAOSTAT domain codes."""
    from ._catalogs import fao_domain_index
    return fao_domain_index()



__all__ = ["fetch_fao", "fao_domain_index"]
