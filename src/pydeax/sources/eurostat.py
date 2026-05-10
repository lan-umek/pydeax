"""
Eurostat data fetcher.

We use the Eurostat REST endpoint ``/eurostat/api/dissemination/sdmx/2.1/data/``
which returns SDMX-JSON.  No API key is required.

If the optional ``eurostat`` library is installed we delegate to it for
nicer dimension handling.

Examples
--------
>>> df = fetch_eurostat("nama_10_gdp", filters={"unit": "CP_MEUR",
...                                              "na_item": "B1GQ",
...                                              "geo": ["DE", "FR", "SI"],
...                                              "time": "2022"})
"""

from __future__ import annotations
from typing import Dict, List, Optional, Union
import pandas as pd
import requests

_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{code}"


def _build_query(filters: Optional[Dict[str, Union[str, List[str]]]]) -> str:
    if not filters:
        return ""
    parts = []
    for k, v in filters.items():
        if isinstance(v, (list, tuple)):
            for it in v:
                parts.append(f"{k}={it}")
        else:
            parts.append(f"{k}={v}")
    return "?" + "&".join(parts) if parts else ""


def fetch_eurostat(table_code: str,
                   filters: Optional[Dict[str, Union[str, List[str]]]] = None,
                   timeout: int = 60) -> pd.DataFrame:
    """Fetch a Eurostat dataset as a long-format DataFrame.

    Parameters
    ----------
    table_code : Eurostat dataset code, e.g. ``"nama_10_gdp"``.
    filters : dict of dimension → value(s) (e.g. {"geo": ["DE", "FR"]}).
              Use the special key ``"time"`` to restrict periods.
    """
    # Try the helper library first
    try:
        import eurostat as _es
        if filters:
            df = _es.get_data_df(table_code, filter_pars=filters)
        else:
            df = _es.get_data_df(table_code)
        return df
    except ImportError:
        pass

    url = _BASE.format(code=table_code) + _build_query(filters)
    headers = {"Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    js = r.json()
    return _sdmx_json_to_long(js)


def _sdmx_json_to_long(js: dict) -> pd.DataFrame:
    """Convert an SDMX-JSON Eurostat reply into a long-format DataFrame."""
    val = js.get("value", {})
    dim_id = js.get("id", [])
    sizes = js.get("size", [])
    dim_meta = js.get("dimension", {})
    # Build category indexers
    cats = []
    for d in dim_id:
        idx = dim_meta[d]["category"]["index"]
        cats.append({v: k for k, v in idx.items()})  # position -> code

    rows = []
    for k, v in val.items():
        flat = int(k)
        coords = []
        for n in sizes[::-1]:
            coords.append(flat % n)
            flat //= n
        coords = coords[::-1]
        row = {dim_id[i]: cats[i][coords[i]] for i in range(len(dim_id))}
        row["value"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def eurostat_table_index() -> pd.DataFrame:
    """Curated, hierarchically organised index of common Eurostat tables."""
    from ._catalogs import eurostat_table_index
    return eurostat_table_index()



__all__ = ["fetch_eurostat", "eurostat_table_index"]
