"""Tests for pydeax.io extended formats."""
import pytest
import pandas as pd
import numpy as np


# ---------- Stata (always available via pandas)
def test_stata_roundtrip(tmp_path):
    from pydeax.io import write_stata, read_stata
    df_in = pd.DataFrame({
        "DMU": ["A", "B", "C", "D"],
        "x_doctors":   [10.0, 20.0, 15.0, 25.0],
        "y_outpatients": [100.0, 200.0, 150.0, 220.0],
    })
    p = tmp_path / "data.dta"
    write_stata(df_in, str(p))
    assert p.exists()
    df_out = read_stata(str(p))
    # All input columns preserved
    for c in df_in.columns:
        assert c in df_out.columns


# ---------- SAS / SPSS need pyreadstat
def test_read_sas_missing_dep_message():
    """When pyreadstat is missing, a clear ImportError is raised."""
    import importlib
    try:
        import pyreadstat   # noqa: F401
        pytest.skip("pyreadstat IS installed - can't test missing-dep path")
    except ImportError:
        from pydeax.io import read_sas
        with pytest.raises(ImportError, match="pyreadstat"):
            read_sas("/nonexistent.sas7bdat")


def test_read_spss_missing_dep_message():
    try:
        import pyreadstat   # noqa: F401
        pytest.skip("pyreadstat IS installed")
    except ImportError:
        from pydeax.io import read_spss
        with pytest.raises(ImportError, match="pyreadstat"):
            read_spss("/nonexistent.sav")


# ---------- SQL via sqlalchemy
def test_read_sql_sqlite(tmp_path):
    sa = pytest.importorskip("sqlalchemy")
    from pydeax.io import read_sql
    db = tmp_path / "test.db"
    engine = sa.create_engine(f"sqlite:///{db}")
    pd.DataFrame({
        "DMU": ["A", "B"], "x": [1.0, 2.0], "y": [10.0, 20.0]
    }).to_sql("dea_data", engine, index=False)
    df = read_sql("SELECT * FROM dea_data", f"sqlite:///{db}")
    assert len(df) == 2
    assert set(df.columns) == {"DMU", "x", "y"}


def test_read_sql_missing_dep():
    try:
        import sqlalchemy   # noqa: F401
        pytest.skip("sqlalchemy IS installed")
    except ImportError:
        from pydeax.io import read_sql
        with pytest.raises(ImportError, match="SQLAlchemy"):
            read_sql("SELECT 1", "sqlite:///x.db")


# ---------- OWID
def test_owid_index():
    from pydeax.io import owid_indicator_index
    df = owid_indicator_index()
    assert len(df) > 0
    assert {"theme", "code", "description", "sign"}.issubset(df.columns)
    # Every code is a non-empty slug
    assert (df["code"].str.len() > 0).all()


@pytest.mark.skip(reason="OWID fetch requires network - skipped in CI")
def test_owid_fetch_smoke():
    from pydeax.io import fetch_owid
    df = fetch_owid("life-expectancy",
                       countries=["USA", "DEU"], year_from=2010, year_to=2020)
    assert len(df) > 0
