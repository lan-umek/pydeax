"""ILOSTAT - International Labour Organization SDMX 2.1 API.

Public endpoint: https://www.ilo.org/sdmx/rest/data/

Example::
    fetch_ilo("EAP_DWAP_SEX_AGE_RT_A", "SVN..._T._T")
"""
from __future__ import annotations
from typing import Optional
import pandas as pd
import requests

_BASE = "https://www.ilo.org/sdmx/rest/data"


def fetch_ilo(dataflow: str, key: str = "all", *,
              start_period: Optional[int] = None,
              end_period: Optional[int] = None,
              timeout: int = 60) -> pd.DataFrame:
    """Fetch SDMX-JSON from ILOSTAT.

    Parameters
    ----------
    dataflow : str
        ILO dataflow code, e.g. ``"EAP_DWAP_SEX_AGE_RT_A"``.
    key : str
        SDMX key string (dimensions separated by ``.``), e.g.
        ``"SVN.AGGREGATE.._T._T"``. Use ``"all"`` for all observations.
    """
    url = f"{_BASE}/{dataflow}/{key}"
    params = {"format": "jsondata"}
    if start_period: params["startPeriod"] = start_period
    if end_period:   params["endPeriod"] = end_period
    r = requests.get(url, params=params,
                       headers={"Accept": "application/json"}, timeout=timeout)
    r.raise_for_status()
    js = r.json()
    return _ilo_to_long(js)


def _ilo_to_long(js: dict) -> pd.DataFrame:
    try:
        ds = js["data"]["dataSets"][0]
        series = ds.get("series", {})
        ser_dims = js["data"]["structure"]["dimensions"]["series"]
        obs_dims = js["data"]["structure"]["dimensions"]["observation"]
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
            row = {**ser_attr, **obs_attr, "value": obs[0]}
            rows.append(row)
    return pd.DataFrame(rows)


def ilo_indicator_index() -> pd.DataFrame:
    """Curated ILOSTAT dataflows; first column is `code`."""
    from ._catalogs import ilo_indicator_index
    return ilo_indicator_index()



__all__ = ["fetch_ilo", "ilo_indicator_index"]
