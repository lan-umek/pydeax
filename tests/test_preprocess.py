"""Tests for pydeax.preprocess."""
import numpy as np
import pandas as pd
import pytest

from pydeax.preprocess import (
    negative_summary, translate_to_positive, shift_by_constant,
    absolute_values, sign_split, drop_negative_columns, drop_negative_rows,
    transform_log, transform_sqrt, transform_standardize,
    transform_normalize, transform_winsorize, apply_expression,
    PreprocessPipeline,
)


@pytest.fixture
def df():
    return pd.DataFrame({
        "DMU": list("ABCDE"),
        "x":   [1.0, 2.0, 3.0, 4.0, 5.0],     # positive
        "y":   [-1.0, -2.0, 3.0, 4.0, 5.0],   # signed
        "z":   [-10.0, -20.0, -5.0, -1.0, 0.0], # all <= 0
    })


# ---------- summary
def test_negative_summary(df):
    s = negative_summary(df)
    by_col = dict(zip(s["column"], s["n_negative"]))
    assert by_col["x"] == 0
    assert by_col["y"] == 2
    assert by_col["z"] == 4   # all four < 0; the zero is NOT negative


# ---------- translate
def test_translate_to_positive(df):
    out, rep = translate_to_positive(df, eps=1.0)
    assert out["y"].min() == pytest.approx(1.0)
    assert out["z"].min() == pytest.approx(1.0)
    # Already-positive column 'x' is left alone (only_if_negative=True default)
    np.testing.assert_array_equal(out["x"].to_numpy(), df["x"].to_numpy())
    # Shifts recorded
    assert "y" in rep.params["shifts_per_column"]
    assert rep.params["shifts_per_column"]["y"] == pytest.approx(3.0)


def test_translate_force_all(df):
    out, rep = translate_to_positive(df, eps=0.5, only_if_negative=False)
    # All numeric columns now have min == eps
    for c in ("x", "y", "z"):
        assert out[c].min() == pytest.approx(0.5)


# ---------- shift
def test_shift_by_constant(df):
    out, rep = shift_by_constant(df, 100, columns=["y"])
    assert (out["y"] == df["y"] + 100).all()
    assert (out["x"] == df["x"]).all()


# ---------- absolute
def test_absolute_values(df):
    out, rep = absolute_values(df)
    assert (out["y"] >= 0).all()
    assert (out["z"] >= 0).all()
    assert "WARNING" in rep.notes


# ---------- sign split
def test_sign_split(df):
    out, rep = sign_split(df, columns=["y"])
    assert "y_pos" in out.columns and "y_neg" in out.columns
    assert "y" not in out.columns
    # y = y_pos - y_neg
    np.testing.assert_array_almost_equal(
        df["y"].to_numpy(), (out["y_pos"] - out["y_neg"]).to_numpy())
    # Both parts non-negative
    assert (out["y_pos"] >= 0).all() and (out["y_neg"] >= 0).all()


# ---------- drop negative columns / rows
def test_drop_negative_columns(df):
    out, rep = drop_negative_columns(df)
    assert "y" not in out.columns and "z" not in out.columns
    assert "x" in out.columns


def test_drop_negative_rows(df):
    out, rep = drop_negative_rows(df, columns=["y"])
    # Rows 0, 1 had y < 0 -> dropped
    assert len(out) == 3
    assert (out["y"] >= 0).all()


# ---------- transforms
def test_log(df):
    out, rep = transform_log(df, columns=["x"], base="e")
    np.testing.assert_array_almost_equal(out["x"].to_numpy(),
                                          np.log(df["x"].to_numpy()))


def test_log_rejects_nonpositive(df):
    with pytest.raises(ValueError, match="<= 0"):
        transform_log(df, columns=["y"], base="e")


def test_sqrt_rejects_negatives(df):
    with pytest.raises(ValueError, match="negative"):
        transform_sqrt(df, columns=["y"])


def test_standardize(df):
    out, rep = transform_standardize(df, columns=["x"])
    assert abs(out["x"].mean()) < 1e-9
    assert abs(out["x"].std(ddof=0) - 1.0) < 1e-6


def test_normalize_minmax(df):
    out, rep = transform_normalize(df, columns=["x"], method="minmax")
    assert out["x"].min() == pytest.approx(0.0)
    assert out["x"].max() == pytest.approx(1.0)


def test_normalize_maxdiv(df):
    out, rep = transform_normalize(df, columns=["x"], method="maxdiv")
    assert out["x"].max() == pytest.approx(1.0)


def test_winsorize(df):
    bigger = df.copy()
    bigger.loc[len(bigger)] = ["F", 1000.0, 0.0, 0.0]
    out, rep = transform_winsorize(bigger, columns=["x"], lower=0.0, upper=0.95)
    assert out["x"].max() < 1000


# ---------- expression
def test_apply_expression_basic(df):
    out, rep = apply_expression(df, "x", "x + 100")
    np.testing.assert_array_almost_equal(out["x"].to_numpy(),
                                          df["x"].to_numpy() + 100)


def test_apply_expression_numpy(df):
    out, rep = apply_expression(df, "x", "np.log1p(x)", new_column="log_x")
    assert "log_x" in out.columns
    np.testing.assert_array_almost_equal(out["log_x"].to_numpy(),
                                          np.log1p(df["x"].to_numpy()))


def test_apply_expression_no_builtins(df):
    # eval is sandboxed - importing should fail
    with pytest.raises(ValueError, match="Failed to evaluate"):
        apply_expression(df, "x", "__import__('os')")


# ---------- pipeline
def test_pipeline_records_steps(df):
    pipe = PreprocessPipeline()
    out, rep1 = translate_to_positive(df, eps=0.5)
    pipe.add(rep1)
    out, rep2 = transform_log(out, columns=["x", "y", "z"])
    pipe.add(rep2)
    assert len(pipe) == 2
    pdf = pipe.as_dataframe()
    assert "method" in pdf.columns and len(pdf) == 2
