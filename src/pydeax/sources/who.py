"""WHO Global Health Observatory (GHO) - free OData API.

API base: https://ghoapi.azureedge.net/api/

    fetch_who("WHOSIS_000001", country=["SVN","DEU"])  # Life expectancy at birth
"""
from __future__ import annotations
from typing import List, Optional
import pandas as pd
import requests

_BASE = "https://ghoapi.azureedge.net/api"


def fetch_who(indicator: str, country: Optional[List[str]] = None,
              year_from: Optional[int] = None,
              year_to: Optional[int] = None,
              timeout: int = 60) -> pd.DataFrame:
    """Fetch a WHO GHO indicator. ``country`` are ISO3 codes."""
    url = f"{_BASE}/{indicator}"
    if country:
        # OData filter
        flt = " or ".join([f"SpatialDim eq '{c}'" for c in country])
        url += f"?$filter={flt}"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    js = r.json()
    rows = []
    for v in js.get("value", []):
        try:
            year = int(v.get("TimeDim"))
        except (TypeError, ValueError):
            continue
        if year_from and year < year_from: continue
        if year_to and year > year_to: continue
        rows.append({
            "indicator": indicator,
            "country": v.get("SpatialDim"),
            "year": year,
            "value": v.get("NumericValue"),
            "sex": v.get("Dim1"),
        })
    return pd.DataFrame(rows)


def who_indicator_index() -> pd.DataFrame:
    """Curated index of WHO Global Health Observatory indicators."""
    from ._catalogs import who_indicator_index
    return who_indicator_index()



__all__ = ["fetch_who", "who_indicator_index"]
