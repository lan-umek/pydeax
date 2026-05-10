"""Tests for pydeax.impute."""
import numpy as np
import pandas as pd
import pytest

from pydeax.impute import (
    missing_summary, ImputationReport,
    impute_mean, impute_median, impute_constant, impute_group_mean,
    impute_drop, impute_knn, impute_iterative, impute_regression,
    impute_panel_ffill, impute_panel_bfill, impute_panel_linear, impute_panel_mean,
    impute_auto,
)


# ---------- fixtures
@pytest.fixture
def cs_df():
    """A small cross-sectional frame with a few NaN cells."""
    return pd.DataFrame({
        "DMU":   list("ABCDEFGH"),
        "group": list("XXXYYYZZ"),
        "x1":    [1.0, 2.0, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0],
        "x2":    [10.0, np.nan, 30.0, 40.0, 50.0, 60.0, np.nan, 80.0],
        "y":     [100.0, 200.0, 300.0, 400.0, np.nan, 600.0, 700.0, 800.0],
    })


@pytest.fixture
def panel_df():
    """A 3-DMU x 4-period panel with NaN gaps."""
    rows = []
    for dmu in ["A", "B", "C"]:
        for t in range(2018, 2022):
            rows.append((dmu, t, np.nan if (dmu == "A" and t == 2019) else 1.0 + (t-2018)))
    df = pd.DataFrame(rows, columns=["DMU", "year", "x"])
    # Add a NaN trailing edge for B
    df.loc[(df["DMU"] == "B") & (df["year"] == 2021), "x"] = np.nan
    # Add a NaN leading edge for C
    df.loc[(df["DMU"] == "C") & (df["year"] == 2018), "x"] = np.nan
    return df


# ---------- diagnostics
def test_missing_summary(cs_df):
    s = missing_summary(cs_df)
    assert {"column", "n_missing", "pct_missing", "dtype", "n_unique"}.issubset(s.columns)
    # x1, x2 each have 2 NaN; y has 1; DMU/group have 0
    by_col = dict(zip(s["column"], s["n_missing"]))
    assert by_col["x1"] == 2 and by_col["x2"] == 2 and by_col["y"] == 1
    assert by_col["DMU"] == 0 and by_col["group"] == 0


# ---------- simple methods
def test_impute_mean(cs_df):
    out, rep = impute_mean(cs_df)
    assert out[["x1", "x2", "y"]].isna().sum().sum() == 0
    assert rep.method == "mean"
    assert rep.n_imputed == 5  # 2 + 2 + 1
    assert "x1" in rep.fill_values


def test_impute_median(cs_df):
    out, rep = impute_median(cs_df, columns=["x1"])
    assert out["x1"].isna().sum() == 0
    # x2/y untouched
    assert out["x2"].isna().sum() == 2
    assert rep.n_imputed == 2


def test_impute_constant(cs_df):
    out, rep = impute_constant(cs_df, value=-999.0, columns=["y"])
    assert out["y"].isna().sum() == 0
    assert (out.loc[cs_df["y"].isna(), "y"] == -999.0).all()
    assert rep.fill_values["y"] == -999.0


def test_impute_drop(cs_df):
    out, rep = impute_drop(cs_df, columns=["x1", "x2", "y"])
    assert out.isna().sum().sum() == 0
    assert rep.n_rows_dropped == 5  # rows 1,2,4,5,6 had NaN in any of x1/x2/y


def test_impute_group_mean(cs_df):
    out, rep = impute_group_mean(cs_df, group_col="group", columns=["x1"])
    # Group X (rows 0..2): values [1, 2, nan] -> nan filled with mean(1,2)=1.5
    assert abs(out.loc[2, "x1"] - 1.5) < 1e-9
    # Group Y (rows 3..5): values [4, 5, nan] -> nan filled with mean(4,5)=4.5
    assert abs(out.loc[5, "x1"] - 4.5) < 1e-9
    assert rep.n_imputed_per_column["x1"] == 2


# ---------- multivariate
def test_impute_knn(cs_df):
    out, rep = impute_knn(cs_df, n_neighbors=3, columns=["x1", "x2", "y"])
    assert out[["x1", "x2", "y"]].isna().sum().sum() == 0
    assert rep.method == "knn"


def test_impute_iterative(cs_df):
    out, rep = impute_iterative(cs_df, columns=["x1", "x2", "y"], max_iter=5)
    assert out[["x1", "x2", "y"]].isna().sum().sum() == 0
    assert rep.method == "iterative"


def test_impute_regression(cs_df):
    out, rep = impute_regression(cs_df, target="y",
                                   features=["x1", "x2"], model="ridge")
    # All predictable rows should have y filled (here only row 4 has y missing
    # and both x1=5, x2=50 observed)
    assert pd.notna(out.loc[4, "y"])
    assert rep.n_imputed_per_column["y"] >= 1


# ---------- panel
def test_impute_panel_ffill(panel_df):
    out, rep = impute_panel_ffill(panel_df, dmu_col="DMU", time_col="year")
    # A's 2019 NaN should be filled with A's 2018 value (1.0)
    a_2019 = out[(out["DMU"] == "A") & (out["year"] == 2019)]["x"].iloc[0]
    assert a_2019 == 1.0
    # C's 2018 leading-edge NaN cannot be ffilled
    c_2018 = out[(out["DMU"] == "C") & (out["year"] == 2018)]["x"].iloc[0]
    assert pd.isna(c_2018)
    assert rep.method == "panel_ffill"


def test_impute_panel_bfill(panel_df):
    out, rep = impute_panel_bfill(panel_df, dmu_col="DMU", time_col="year")
    # C's 2018 NaN should be filled with C's 2019 value
    c_2018 = out[(out["DMU"] == "C") & (out["year"] == 2018)]["x"].iloc[0]
    assert c_2018 == 2.0  # 1+(2019-2018) = 2
    # B's 2021 trailing NaN cannot be bfilled
    b_2021 = out[(out["DMU"] == "B") & (out["year"] == 2021)]["x"].iloc[0]
    assert pd.isna(b_2021)


def test_impute_panel_linear(panel_df):
    out, rep = impute_panel_linear(panel_df, dmu_col="DMU", time_col="year",
                                     limit_direction="both")
    # All NaNs should be filled (with extrapolation)
    assert out["x"].isna().sum() == 0
    # A has values 1,?,3,4 -> linear gives ? = 2
    a_2019 = out[(out["DMU"] == "A") & (out["year"] == 2019)]["x"].iloc[0]
    assert abs(a_2019 - 2.0) < 1e-9


def test_impute_panel_mean(panel_df):
    out, rep = impute_panel_mean(panel_df, dmu_col="DMU")
    assert out["x"].isna().sum() == 0
    # B's 2021 NaN should be mean of B's other periods (1,2,3) = 2
    b_2021 = out[(out["DMU"] == "B") & (out["year"] == 2021)]["x"].iloc[0]
    assert abs(b_2021 - 2.0) < 1e-9


# ---------- auto
def test_impute_auto_dispatch(cs_df, panel_df):
    out_m, _ = impute_auto(cs_df, "mean")
    assert out_m[["x1", "x2", "y"]].isna().sum().sum() == 0

    out_p, _ = impute_auto(panel_df, "panel_linear",
                            dmu_col="DMU", time_col="year")
    assert out_p["x"].isna().sum() == 0

    with pytest.raises(ValueError):
        impute_auto(cs_df, "panel_ffill")  # missing dmu/time cols

    with pytest.raises(ValueError):
        impute_auto(cs_df, "regression")  # missing target

    with pytest.raises(ValueError):
        impute_auto(cs_df, "no_such_method")


def test_report_dataframe(cs_df):
    out, rep = impute_mean(cs_df)
    rdf = rep.as_dataframe()
    assert "n_imputed" in rdf.columns
    assert (rdf["n_imputed"] >= 0).all()
    assert rep.n_imputed == int(rdf["n_imputed"].sum())
