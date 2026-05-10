"""Per-source code validation against the live API.

For each source, ``validate_codes(source, codes, ...)`` runs a *minimal* fetch
for every code (one country, one period where possible) and returns a
DataFrame with status and notes. This lets the user check the curated catalog
against the current state of the API.

This module is intentionally lightweight - it reuses the existing
``fetch_*`` functions and just wraps them with timeout / error capture.
"""
from __future__ import annotations
from typing import Callable, List, Optional, Tuple
import pandas as pd


def _validate_one(source: str, code: str,
                   timeout: float = 15.0) -> Tuple[str, str]:
    """Try a minimal fetch for a single code.

    Returns ``(status, notes)`` where status is one of:
      ``"ok"``        - fetch returned non-empty result
      ``"empty"``     - fetch succeeded but returned 0 rows
      ``"404"``       - code not found on the API
      ``"too-large"`` - 413; the code exists, query was too wide
      ``"timeout"``   - server too slow
      ``"error"``     - any other failure
    """
    try:
        if source == "Eurostat":
            from .eurostat import fetch_eurostat
            df = fetch_eurostat(code, filters={"geo": "DE", "time": "2022"})
        elif source == "OECD":
            from .oecd import fetch_oecd
            df = fetch_oecd(code, "all")
        elif source == "World Bank":
            from .worldbank import fetch_worldbank
            df = fetch_worldbank(code, ["USA"],
                                   year_from=2022, year_to=2022)
        elif source == "IMF":
            from .imf import fetch_imf
            df = fetch_imf(code, ["USA"], year_from=2022, year_to=2022)
        elif source == "WHO":
            from .who import fetch_who
            df = fetch_who(code, country=["USA"],
                             year_from=2022, year_to=2022)
        elif source == "ILO":
            from .ilo import fetch_ilo
            df = fetch_ilo(code, key="all")
        elif source == "FAO":
            from .fao import fetch_fao
            df = fetch_fao(code, ["USA"], year_from=2022, year_to=2022)
        elif source == "SURS":
            from .surs import fetch_surs
            df = fetch_surs(code)
        elif source == "ECB":
            from .ecb import fetch_ecb
            df = fetch_ecb(code, start_period="2022", end_period="2022")
        else:
            return "error", f"unknown source: {source}"
    except Exception as e:
        msg = str(e)
        ml = msg.lower()
        if "404" in msg or "not found" in ml:
            return "404", "code not found on API"
        if "413" in msg or "request entity too large" in ml:
            # the code exists, the filter was just too wide
            return "too-large", "413 (code exists; filter too broad)"
        if "timeout" in ml or "timed out" in ml:
            return "timeout", "server too slow"
        if "no data" in ml or "no series" in ml:
            return "empty", msg[:120]
        return "error", msg[:120]

    if df is None or df.empty:
        return "empty", "fetch returned 0 rows"
    return "ok", f"{len(df)} rows in test fetch"


def validate_codes(source: str, codes: List[str], *,
                    progress_callback: Optional[Callable[[int, int, str], bool]] = None
                    ) -> pd.DataFrame:
    """Validate a list of codes for ``source``.

    Parameters
    ----------
    source : str
        Source name as used in :data:`SOURCES`
        (``"Eurostat"``, ``"OECD"``, ``"World Bank"``, ...).
    codes : list of str
        Codes to test.
    progress_callback : callable, optional
        Called with ``(i, total, current_code)`` before each test. May
        return ``False`` to cancel the run early.

    Returns
    -------
    pandas.DataFrame
        Columns: ``code``, ``status``, ``notes``.
    """
    rows = []
    total = len(codes)
    for i, code in enumerate(codes):
        if progress_callback is not None:
            cont = progress_callback(i, total, code)
            if cont is False:
                break
        status, notes = _validate_one(source, code)
        rows.append({"code": code, "status": status, "notes": notes})
    if progress_callback is not None:
        progress_callback(len(rows), total, "")
    return pd.DataFrame(rows)


__all__ = ["validate_codes"]
