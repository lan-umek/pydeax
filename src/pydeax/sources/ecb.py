"""ECB Statistical Data Warehouse (SDW) - SDMX 2.1 REST API.

Base: https://data-api.ecb.europa.eu/service/data

Example: monthly EUR-USD exchange rate::

    fetch_ecb("EXR/M.USD.EUR.SP00.A")
"""
from __future__ import annotations
from typing import Optional
import pandas as pd
import requests

_BASE = "https://data-api.ecb.europa.eu/service/data"


def fetch_ecb(series_key: str, *, start_period: Optional[str] = None,
              end_period: Optional[str] = None,
              timeout: int = 60) -> pd.DataFrame:
    """Fetch ECB SDW series via SDMX-JSON.

    series_key : "DATAFLOW/dim1.dim2.dim3..." e.g. "EXR/M.USD.EUR.SP00.A"
    """
    url = f"{_BASE}/{series_key}"
    params = {"format": "jsondata"}
    if start_period: params["startPeriod"] = start_period
    if end_period:   params["endPeriod"] = end_period
    r = requests.get(url, params=params,
                       headers={"Accept": "application/json"}, timeout=timeout)
    r.raise_for_status()
    js = r.json()
    try:
        ds = js["dataSets"][0]
        series = ds.get("series", {})
        ser_dims = js["structure"]["dimensions"]["series"]
        obs_dims = js["structure"]["dimensions"]["observation"]
    except KeyError:
        return pd.DataFrame()
    rows = []
    for ser_key, ser in series.items():
        c = list(map(int, ser_key.split(":")))
        ser_attr = {ser_dims[i]["id"]: ser_dims[i]["values"][c[i]]["id"]
                    for i in range(len(ser_dims))}
        for obs_key, obs in ser.get("observations", {}).items():
            o = list(map(int, obs_key.split(":")))
            obs_attr = {obs_dims[i]["id"]: obs_dims[i]["values"][o[i]]["id"]
                        for i in range(len(obs_dims))}
            rows.append({**ser_attr, **obs_attr, "value": obs[0]})
    return pd.DataFrame(rows)


def ecb_series_index() -> pd.DataFrame:
    """Curated ECB SDW series keys; first column is `code`."""
    from ._catalogs import ecb_series_index
    return ecb_series_index()



__all__ = ["fetch_ecb", "ecb_series_index"]
