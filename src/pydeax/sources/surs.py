"""SURS - Statistical Office of the Republic of Slovenia, PxWeb 2.0 API.

Base: https://pxweb.stat.si/SiStatData/api/v1/sl/SiStatData

Example: fetch GDP::

    fetch_surs("0301921S.PX")    # opens the PxWeb metadata for the table
    fetch_surs("0301921S.PX", query=...)  # POST query to retrieve data
"""
from __future__ import annotations
from typing import Optional, Dict, Any
import pandas as pd
import requests

_BASE = "https://pxweb.stat.si/SiStatData/api/v1/en/SiStatData"


def fetch_surs(table_path: str, *, query: Optional[Dict[str, Any]] = None,
               timeout: int = 60) -> pd.DataFrame:
    """Fetch a SURS PxWeb table.

    Parameters
    ----------
    table_path : str
        Path under SiStatData, e.g. ``"03_national_accounts/04_03019_GDP_quart/0301921S.PX"``.
    query : dict, optional
        PxWeb JSON query body. If ``None`` we POST an empty query that returns
        the entire table (use carefully -- can be huge).
    """
    url = f"{_BASE}/{table_path}"
    if query is None:
        # Fetch metadata first to learn the dimensions
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return pd.DataFrame()  # caller should then build a query
    r = requests.post(url, json=query, timeout=timeout)
    r.raise_for_status()
    js = r.json()
    return _pxweb_json_to_long(js)


def _pxweb_json_to_long(js: dict) -> pd.DataFrame:
    """Convert PxWeb JSON-stat reply into a long-format DataFrame."""
    try:
        cols = js["columns"]
        data = js["data"]
    except KeyError:
        return pd.DataFrame()
    rows = []
    for row in data:
        keys = row.get("key", [])
        vals = row.get("values", [None])
        rec = {cols[i]["text"]: keys[i] for i in range(len(keys))}
        rec["value"] = vals[0]
        rows.append(rec)
    return pd.DataFrame(rows)


def surs_table_index() -> pd.DataFrame:
    """Curated index of SURS PxWeb tables; first column is `code`."""
    from ._catalogs import surs_table_index
    return surs_table_index()



__all__ = ["fetch_surs", "surs_table_index"]
