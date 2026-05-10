"""
OECD SDMX-JSON fetcher.

OECD's public stats API (``stats.oecd.org/SDMX-JSON``) is being replaced by
the OECD.Stat API (``sdmx.oecd.org/public/rest``).  We try both.

Examples
--------
>>> df = fetch_oecd("HEALTH_STAT", "DOCT_TOT.SVK+SVN+CZE+HUN+POL.A.2020")
"""

from __future__ import annotations
from typing import Optional
import pandas as pd
import requests

_LEGACY = "https://stats.oecd.org/SDMX-JSON/data/{dataset}/{filter}/all"
_NEW    = "https://sdmx.oecd.org/public/rest/data/{dataset}/{filter}?format=jsondata"


def fetch_oecd(dataset: str, filter_str: str = "all", timeout: int = 60) -> pd.DataFrame:
    """Fetch from OECD SDMX. Returns a long-format DataFrame.

    Parameters
    ----------
    dataset : OECD dataset code (e.g. ``"HEALTH_STAT"``).
    filter_str : SDMX filter string with ``+``-separated codes per dim,
                 ``.``-separated dims, e.g. ``"DOCT_TOT.SVK+SVN.A.2020"``.
    """
    for url_template in (_NEW, _LEGACY):
        url = url_template.format(dataset=dataset, filter=filter_str)
        try:
            r = requests.get(url, headers={"Accept": "application/json"}, timeout=timeout)
            if r.status_code == 200:
                return _oecd_json_to_long(r.json())
        except requests.RequestException:
            continue
    raise RuntimeError(f"OECD fetch failed for dataset={dataset!r} filter={filter_str!r}")


def _oecd_json_to_long(js: dict) -> pd.DataFrame:
    ds = js["dataSets"][0]
    series = ds.get("series", {})
    obs_dims = js["structure"]["dimensions"]["observation"]
    ser_dims = js["structure"]["dimensions"]["series"]

    rows = []
    for ser_key, ser in series.items():
        coords_ser = list(map(int, ser_key.split(":")))
        ser_attr = {ser_dims[i]["id"]: ser_dims[i]["values"][coords_ser[i]]["id"]
                    for i in range(len(ser_dims))}
        for obs_key, obs in ser.get("observations", {}).items():
            coords_obs = list(map(int, obs_key.split(":")))
            obs_attr = {obs_dims[i]["id"]: obs_dims[i]["values"][coords_obs[i]]["id"]
                        for i in range(len(obs_dims))}
            row = {**ser_attr, **obs_attr, "value": obs[0]}
            rows.append(row)
    return pd.DataFrame(rows)



def oecd_dataset_index() -> "pd.DataFrame":
    """Curated index of common OECD dataset codes (SDMX)."""
    from ._catalogs import oecd_dataset_index
    return oecd_dataset_index()


__all__ = ["fetch_oecd", "oecd_dataset_index"]
