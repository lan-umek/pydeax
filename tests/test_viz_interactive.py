"""Tests for pydeax.viz.interactive (Plotly figures)."""
import numpy as np
import pytest

# Skip if plotly not installed
plotly = pytest.importorskip("plotly")
from plotly.graph_objects import Figure

from pydeax.viz.interactive import (plot_frontier_3d,
                                       plot_reference_network,
                                       plot_malmquist_animation,
                                       plot_two_stage_sankey,
                                       plot_cross_efficiency_heatmap,
                                       plot_slack_waterfall)
from pydeax import ccr, sbm, malmquist, cross_efficiency
from pydeax.datasets import load_hospitals, load_panel_hospitals


@pytest.fixture
def hosp():
    df = load_hospitals().reset_index()
    X = df[["x_doctors", "x_beds"]].to_numpy(float)
    Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
    return df, X, Y


@pytest.fixture
def panel_hosp():
    df = load_panel_hospitals().reset_index()
    return df


# ---------- 4.1 frontier 3D
def test_frontier_3d_basic(hosp):
    df, X, Y = hosp
    fig = plot_frontier_3d(X, Y, dmu_names=df["DMU"].tolist())
    assert isinstance(fig, Figure)
    assert len(fig.data) == 1


def test_frontier_3d_with_efficiency(hosp):
    df, X, Y = hosp
    eff = ccr(X, Y, orientation="input").efficiency
    fig = plot_frontier_3d(X, Y, efficiency=eff, dmu_names=df["DMU"].tolist())
    assert isinstance(fig, Figure)


def test_frontier_3d_too_few_dims_raises():
    X = np.array([[1.0]])  # only 1 input
    Y = np.array([[1.0]])
    with pytest.raises(ValueError, match="2 inputs"):
        plot_frontier_3d(X, Y)


# ---------- 4.3 reference network
def test_reference_network_basic(hosp):
    df, X, Y = hosp
    res = ccr(X, Y, orientation="input")
    fig = plot_reference_network(res, dmu_names=df["DMU"].tolist())
    assert isinstance(fig, Figure)
    # Should have at least 1 trace (nodes) + edges
    assert len(fig.data) >= 1


def test_reference_network_no_lambdas_raises():
    class FakeResult:
        lambdas = None
    with pytest.raises(ValueError, match="lambdas"):
        plot_reference_network(FakeResult())


# ---------- 4.4 Malmquist animation
def test_malmquist_animation_basic(panel_hosp):
    # Build panel arrays
    df = panel_hosp
    periods = sorted(df["Time"].unique())
    dmus = sorted(df["DMU"].unique())
    panel_X, panel_Y = [], []
    for t in periods:
        sub = df[df["Time"] == t].set_index("DMU").reindex(dmus)
        panel_X.append(sub[["x_doctors", "x_beds"]].to_numpy(float))
        panel_Y.append(sub[["y_outpatients", "y_inpatients"]].to_numpy(float))
    mq = malmquist(panel_X, panel_Y, dmu_names=dmus)
    fig = plot_malmquist_animation(mq)
    assert isinstance(fig, Figure)
    # Should have animation frames
    assert hasattr(fig, "frames") and len(fig.frames) >= 1


# ---------- 4.5 two-stage Sankey
def test_two_stage_sankey_basic():
    n = 10
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 10, size=(n, 2))
    Z = rng.uniform(5, 50, size=(n, 1))
    Y = rng.uniform(10, 100, size=(n, 2))
    fig = plot_two_stage_sankey(X, Z, Y,
                                  input_names=["deposits", "labour"],
                                  intermediate_names=["loans"],
                                  output_names=["revenue", "fees"])
    assert isinstance(fig, Figure)


# ---------- 4.6 cross-eff heatmap
def test_cross_efficiency_heatmap_basic(hosp):
    df, X, Y = hosp
    xe = cross_efficiency(X, Y, secondary="benevolent")
    # Cross-efficiency stores the matrix in extra
    M = xe.extra.get("cross_matrix") if xe.extra else None
    if M is None:
        # Fallback: just use a dummy n x n matrix
        n = len(xe.efficiency)
        M = np.outer(xe.efficiency, xe.efficiency)
    fig = plot_cross_efficiency_heatmap(M, dmu_names=df["DMU"].tolist(),
                                          cluster=False)
    assert isinstance(fig, Figure)


def test_cross_efficiency_heatmap_with_clustering():
    rng = np.random.default_rng(0)
    M = rng.uniform(0, 1, size=(5, 5))
    fig = plot_cross_efficiency_heatmap(M, cluster=True)
    assert isinstance(fig, Figure)


# ---------- 4.8 slack waterfall
def test_slack_waterfall_basic(hosp):
    df, X, Y = hosp
    res = sbm(X, Y, orientation="input", rts="vrs")
    # Find an inefficient DMU
    o = int(np.nanargmin(res.efficiency))
    fig = plot_slack_waterfall(res, o, dmu_names=df["DMU"].tolist())
    assert isinstance(fig, Figure)


def test_slack_waterfall_no_slacks_raises():
    class FakeResult:
        slacks_input = None
    with pytest.raises(ValueError, match="slacks"):
        plot_slack_waterfall(FakeResult(), 0)


# ---------- import safety
def test_lazy_plotly_import():
    """The interactive module's _require_plotly raises clearly when
    plotly is absent (we can't easily test the absence path here, but
    confirm the helper exists)."""
    from pydeax.viz.interactive import _require_plotly
    go = _require_plotly()
    assert hasattr(go, "Figure")
