"""Interactive Plotly visualizations for DEA results.

Each function returns a ``plotly.graph_objects.Figure`` that can be
shown (``fig.show()``), embedded in a notebook, exported to HTML
(``fig.write_html``) or PNG (``fig.write_image``).

Plotly is an *optional* dependency; the import is lazy so the rest of
pydeax keeps working even when plotly is missing. Install with
``pip install pydeax[viz]`` or directly ``pip install plotly``.

Functions:
    plot_frontier_3d           -- 3D efficiency frontier with hover info
    plot_reference_network     -- DMU -> peer arrows from a DEAResult
    plot_malmquist_animation   -- per-period MI animation
    plot_two_stage_sankey      -- Sankey flow for two-stage DEA
    plot_cross_efficiency_heatmap -- cross-eff matrix with dendrogram
    plot_slack_waterfall       -- input/output slack contributions
"""
from __future__ import annotations
from typing import Optional, Sequence, Any
import numpy as np


def _require_plotly():
    try:
        import plotly.graph_objects as go
        return go
    except ImportError as e:
        raise ImportError(
            "Interactive visualisations require plotly. "
            "Install with: pip install plotly"
        ) from e


# ---------------------------------------------------------------------------
# 4.1 - 3D frontier
# ---------------------------------------------------------------------------
def plot_frontier_3d(inputs, outputs, *,
                       efficiency=None,
                       dmu_names: Optional[Sequence[str]] = None,
                       title: str = "DEA frontier (3D)") -> Any:
    """Interactive 3D scatter of DMUs with hover info.

    Uses the first two inputs as x/y axes and the first output as z.
    DMUs are coloured by efficiency (if provided) or uniformly otherwise.

    Returns a Plotly Figure.
    """
    go = _require_plotly()
    X = np.asarray(inputs, float)
    Y = np.asarray(outputs, float)
    if X.ndim == 1: X = X.reshape(-1, 1)
    if Y.ndim == 1: Y = Y.reshape(-1, 1)
    n = X.shape[0]
    if X.shape[1] < 2 or Y.shape[1] < 1:
        raise ValueError("Need at least 2 inputs and 1 output for 3D plot.")
    names = list(dmu_names) if dmu_names is not None else \
                [f"DMU{i+1}" for i in range(n)]

    text = [f"<b>{n_}</b><br>x1={x1:.2f}<br>x2={x2:.2f}<br>y1={y1:.2f}"
            for n_, x1, x2, y1
            in zip(names, X[:, 0], X[:, 1], Y[:, 0])]
    if efficiency is not None:
        text = [t + f"<br>eff={e:.3f}" for t, e in zip(text, efficiency)]

    marker = dict(size=8,
                  color=efficiency if efficiency is not None else "steelblue",
                  colorscale="Viridis" if efficiency is not None else None,
                  showscale=efficiency is not None,
                  colorbar=dict(title="efficiency") if efficiency is not None
                              else None)
    fig = go.Figure(data=[go.Scatter3d(
        x=X[:, 0], y=X[:, 1], z=Y[:, 0],
        mode="markers+text",
        marker=marker, text=names, textposition="top center",
        hovertext=text, hoverinfo="text",
    )])
    fig.update_layout(
        title=title,
        scene=dict(xaxis_title="input 1", yaxis_title="input 2",
                    zaxis_title="output 1"),
        height=600,
    )
    return fig


# ---------------------------------------------------------------------------
# 4.3 - Reference-set network
# ---------------------------------------------------------------------------
def plot_reference_network(result, *,
                              threshold: float = 0.01,
                              dmu_names: Optional[Sequence[str]] = None,
                              title: str = "Reference-set network") -> Any:
    """Network graph showing which DMUs serve as references for which.

    From a DEAResult.lambdas matrix: each non-zero lambda_jk becomes an
    arrow ``DMU_j -> DMU_k`` with thickness proportional to the value.
    Efficient DMUs (lambda > 0 incoming from many others) cluster
    together.

    Layout uses a circular arrangement so every DMU is visible.
    """
    go = _require_plotly()
    if not hasattr(result, "lambdas") or result.lambdas is None:
        raise ValueError("DEAResult has no lambdas; rerun with a model "
                          "that returns peer weights.")
    L = np.asarray(result.lambdas, float)
    n = L.shape[0]
    names = list(dmu_names) if dmu_names is not None else \
                (result.dmu_names or [f"DMU{i+1}" for i in range(n)])

    # Place DMUs on a circle
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos_x = np.cos(angles); pos_y = np.sin(angles)

    # Edge traces (one trace per source DMU for thickness control)
    edge_traces = []
    for j in range(n):
        for k in range(n):
            if j == k or L[j, k] < threshold: continue
            edge_traces.append(go.Scatter(
                x=[pos_x[j], pos_x[k]],
                y=[pos_y[j], pos_y[k]],
                mode="lines",
                line=dict(width=0.5 + 4 * L[j, k], color="rgba(80,80,80,0.4)"),
                hoverinfo="none", showlegend=False,
            ))
    # Node trace
    n_in = (L > threshold).sum(axis=0) - (np.diag(L) > threshold).astype(int)
    nodes = go.Scatter(
        x=pos_x, y=pos_y, mode="markers+text",
        marker=dict(size=12 + 3 * n_in,
                     color=n_in, colorscale="Viridis",
                     colorbar=dict(title="incoming refs"),
                     line=dict(width=1, color="white")),
        text=names, textposition="top center",
        hovertext=[f"<b>{names[i]}</b><br>incoming refs: {n_in[i]}"
                    for i in range(n)],
        hoverinfo="text", showlegend=False,
    )
    fig = go.Figure(data=edge_traces + [nodes])
    fig.update_layout(
        title=title,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=600,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# 4.4 - Malmquist animation
# ---------------------------------------------------------------------------
def plot_malmquist_animation(mq_result, *,
                                title: str = "Malmquist productivity over time") -> Any:
    """Animate Malmquist Index per period.

    Each frame is a bar chart of MI for all DMUs in that period
    transition. Use the play button to step through periods.
    """
    go = _require_plotly()
    if not hasattr(mq_result, "mi"):
        raise ValueError("Pass a MalmquistResult with .mi attribute.")
    mi = np.asarray(mq_result.mi, float)
    n, T_minus_1 = mi.shape
    dmus = mq_result.dmu_names or [f"DMU{i+1}" for i in range(n)]
    periods = mq_result.period_names or [f"t{t}->t{t+1}"
                                            for t in range(T_minus_1)]

    # First-frame data
    fig = go.Figure(
        data=[go.Bar(x=dmus, y=mi[:, 0],
                      marker_color=["#2E933C" if v > 1 else "#C44536"
                                     for v in mi[:, 0]])],
        layout=go.Layout(
            title=f"{title} - {periods[0]}",
            xaxis=dict(title="DMU"), yaxis=dict(title="MI", range=[0, mi.max() * 1.1]),
            updatemenus=[dict(type="buttons",
                                buttons=[dict(label="Play", method="animate",
                                                args=[None, {"frame": {"duration": 800}}])])],
        ),
        frames=[go.Frame(
            data=[go.Bar(x=dmus, y=mi[:, t],
                          marker_color=["#2E933C" if v > 1 else "#C44536"
                                         for v in mi[:, t]])],
            name=periods[t],
            layout=go.Layout(title=f"{title} - {periods[t]}"))
            for t in range(T_minus_1)],
    )
    fig.update_layout(height=520)
    return fig


# ---------------------------------------------------------------------------
# 4.5 - Two-stage Sankey
# ---------------------------------------------------------------------------
def plot_two_stage_sankey(inputs, intermediates, outputs, *,
                              dmu_names: Optional[Sequence[str]] = None,
                              input_names: Optional[Sequence[str]] = None,
                              intermediate_names: Optional[Sequence[str]] = None,
                              output_names: Optional[Sequence[str]] = None,
                              top: int = 10,
                              title: str = "Two-stage DEA flow") -> Any:
    """Sankey diagram of input -> intermediate -> output volumes.

    For visualisation we sum each variable across DMUs (or take the top
    ``top`` DMUs by total intermediate volume). Use it to inspect the
    overall production network shape, not per-DMU detail.
    """
    go = _require_plotly()
    X = np.asarray(inputs, float)
    Z = np.asarray(intermediates, float)
    Y = np.asarray(outputs, float)
    if X.ndim == 1: X = X.reshape(-1, 1)
    if Z.ndim == 1: Z = Z.reshape(-1, 1)
    if Y.ndim == 1: Y = Y.reshape(-1, 1)
    m, k, s = X.shape[1], Z.shape[1], Y.shape[1]

    in_lab = list(input_names) if input_names is not None else \
                 [f"x{i+1}" for i in range(m)]
    int_lab = list(intermediate_names) if intermediate_names is not None else \
                  [f"z{j+1}" for j in range(k)]
    out_lab = list(output_names) if output_names is not None else \
                  [f"y{r+1}" for r in range(s)]
    labels = in_lab + int_lab + out_lab

    # Aggregate flows over all DMUs (sum)
    Xsum = X.sum(axis=0); Zsum = Z.sum(axis=0); Ysum = Y.sum(axis=0)
    sources, targets, values = [], [], []
    # input -> intermediate: split each input proportionally to intermediates
    for i in range(m):
        for j in range(k):
            sources.append(i); targets.append(m + j)
            values.append(Xsum[i] * (Zsum[j] / Zsum.sum()))
    # intermediate -> output: split each intermediate proportionally
    for j in range(k):
        for r in range(s):
            sources.append(m + j); targets.append(m + k + r)
            values.append(Zsum[j] * (Ysum[r] / Ysum.sum()))

    fig = go.Figure(go.Sankey(
        node=dict(label=labels, pad=15, thickness=20,
                    color=["#0F4C5C"] * m + ["#E9C46A"] * k + ["#2E933C"] * s),
        link=dict(source=sources, target=targets, value=values),
    ))
    fig.update_layout(title=title, height=520)
    return fig


# ---------------------------------------------------------------------------
# 4.6 - Cross-efficiency heatmap with dendrogram
# ---------------------------------------------------------------------------
def plot_cross_efficiency_heatmap(cross_matrix, *,
                                       dmu_names: Optional[Sequence[str]] = None,
                                       cluster: bool = True,
                                       title: str = "Cross-efficiency matrix") -> Any:
    """Heatmap of an n x n cross-efficiency matrix.

    When ``cluster=True``, hierarchical clustering reorders rows and
    columns so similar DMUs are adjacent (uses scipy.cluster.hierarchy).
    """
    go = _require_plotly()
    M = np.asarray(cross_matrix, float)
    n = M.shape[0]
    names = list(dmu_names) if dmu_names is not None else \
                [f"DMU{i+1}" for i in range(n)]

    if cluster:
        try:
            from scipy.cluster.hierarchy import linkage, leaves_list
            from scipy.spatial.distance import pdist
            order = leaves_list(linkage(pdist(M), method="average"))
            M = M[order][:, order]
            names = [names[i] for i in order]
        except ImportError:
            pass

    fig = go.Figure(data=go.Heatmap(
        z=M, x=names, y=names,
        colorscale="RdYlGn", zmin=0, zmax=1,
        colorbar=dict(title="cross-eff"),
        hovertemplate="rater <b>%{y}</b><br>ratee <b>%{x}</b><br>"
                       "cross-eff %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(title=title, height=600,
                       xaxis=dict(side="top"),
                       yaxis=dict(autorange="reversed"))
    return fig


# ---------------------------------------------------------------------------
# 4.8 - Slack waterfall
# ---------------------------------------------------------------------------
def plot_slack_waterfall(result, dmu_index: int, *,
                              dmu_names: Optional[Sequence[str]] = None,
                              input_names: Optional[Sequence[str]] = None,
                              output_names: Optional[Sequence[str]] = None,
                              title: Optional[str] = None) -> Any:
    """Waterfall chart of input slacks and output slacks for one DMU.

    Useful for explaining *why* a particular DMU is inefficient: the
    input bars (red, negative) show how much each input could be
    reduced, the output bars (green, positive) how much each output
    could grow.
    """
    go = _require_plotly()
    if not hasattr(result, "slacks_input") or result.slacks_input is None:
        raise ValueError("Result has no input slacks; rerun with a "
                          "model that returns slacks (SBM, additive, ...).")
    o = int(dmu_index)
    s_in = np.asarray(result.slacks_input)[o]
    s_out = np.asarray(result.slacks_output)[o] \
                if result.slacks_output is not None else np.array([])
    in_lab = (list(input_names) if input_names is not None
                else (result.input_names or [f"x{i+1}" for i in range(len(s_in))]))
    out_lab = (list(output_names) if output_names is not None
                 else (result.output_names or [f"y{r+1}"
                                                  for r in range(len(s_out))]))
    dmu = (dmu_names[o] if dmu_names is not None
            else (result.dmu_names[o] if result.dmu_names else f"DMU{o+1}"))
    title = title or f"Slack contributions for {dmu}"

    labels = ([f"{c} (input slack)" for c in in_lab]
              + [f"{c} (output slack)" for c in out_lab])
    values = list((-s_in)) + list(s_out)
    colors = (["#C44536"] * len(s_in) + ["#2E933C"] * len(s_out))

    fig = go.Figure(go.Bar(
        x=labels, y=values, marker_color=colors,
        hovertemplate="%{x}<br>slack = %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=title, height=420,
        xaxis_title="variable",
        yaxis_title="slack (negative = input excess, positive = output deficit)",
    )
    return fig


__all__ = [
    "plot_frontier_3d", "plot_reference_network",
    "plot_malmquist_animation", "plot_two_stage_sankey",
    "plot_cross_efficiency_heatmap", "plot_slack_waterfall",
]
