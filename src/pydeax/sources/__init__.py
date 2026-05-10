"""External data sources — return pandas DataFrames suitable for DEA.

* :func:`fetch_eurostat`   — Eurostat dissemination API (JSON-stat / SDMX).
* :func:`fetch_oecd`       — OECD SDMX-JSON.
* :func:`fetch_worldbank`  — World Bank Indicators API.
* :func:`build_dea_input`  — wide-format DataFrame indexed by DMU
  with one row per DMU and selected indicators as columns.

Each fetch_* function has a companion ``*_index() / *_indicator_index() /
*_dataset_index()`` returning a curated catalog DataFrame whose first
column is named ``code`` (the identifier the fetch function expects) and
which is enriched with theme & description columns for browsing.
"""

from .eurostat import fetch_eurostat, eurostat_table_index
from .oecd import fetch_oecd, oecd_dataset_index
from .worldbank import fetch_worldbank, worldbank_indicator_index
from .imf import fetch_imf, imf_indicator_index
from .who import fetch_who, who_indicator_index
from .ilo import fetch_ilo, ilo_indicator_index
from .fao import fetch_fao, fao_domain_index
from .surs import fetch_surs, surs_table_index
from .ecb import fetch_ecb, ecb_series_index
from ._helpers import build_dea_input

__all__ = ["fetch_eurostat", "eurostat_table_index",
           "fetch_oecd", "oecd_dataset_index",
           "fetch_worldbank", "worldbank_indicator_index",
           "fetch_imf", "imf_indicator_index",
           "fetch_who", "who_indicator_index",
           "fetch_ilo", "ilo_indicator_index",
           "fetch_fao", "fao_domain_index",
           "fetch_surs", "surs_table_index",
           "fetch_ecb", "ecb_series_index",
           "build_dea_input"]
