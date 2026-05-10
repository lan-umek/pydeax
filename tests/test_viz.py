"""Smoke tests for the matplotlib visualisations."""

import matplotlib
matplotlib.use("Agg")  # headless for CI / tests

import numpy as np
from pydeax import ccr, sbm
from pydeax.datasets import load_charnes1981, load_banker1984
from pydeax.viz import (plot_efficiency_bar, plot_frontier_2d,
                         plot_reference_set, plot_slack_chart, dashboard)


def test_efficiency_bar_renders():
    df = load_charnes1981()
    res = ccr(df[["x1", "x2"]].values, df[["y1"]].values,
              dmu_names=df.index.tolist())
    ax = plot_efficiency_bar(res)
    assert ax is not None


def test_frontier_2d_runs():
    df = load_banker1984()
    X = df[["x"]].values; Y = df[["y"]].values
    res = ccr(X, Y, dmu_names=df.index.tolist())
    ax = plot_frontier_2d(res, X, Y)
    assert ax is not None


def test_dashboard_returns_figure():
    df = load_charnes1981()
    res = sbm(df[["x1", "x2"]].values, df[["y1"]].values,
              dmu_names=df.index.tolist())
    fig = dashboard(res)
    assert fig is not None
