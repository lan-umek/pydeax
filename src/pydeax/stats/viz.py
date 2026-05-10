"""matplotlib visualisations for the statistics module."""

from __future__ import annotations
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..viz._style import apply_style, PALETTE


def plot_correlation_heatmap(corr: pd.DataFrame, *, pvalues: Optional[pd.DataFrame] = None,
                              annotate: bool = True, ax=None,
                              title: Optional[str] = None):
    """Heatmap of a correlation matrix with adaptive font sizing.

    Cells where the p-value is below 0.05 (if ``pvalues`` is given) get a
    bold border to highlight significance.

    Font sizes and label format adapt to ``n`` columns:
    * n <= 5 : large fonts, "0.94" format
    * 6 <= n <= 10 : medium fonts, ".94" format (drops the leading 0)
    * n > 10 : small fonts, "94" format (just the percentage as integer)
    For very large matrices (n > 18) the cell text is suppressed entirely.
    """
    apply_style()
    n = len(corr.columns)
    if ax is None:
        # Figure auto-grows with n; min 5 inches for tiny matrices
        side = max(5.0, 0.55 * n + 3.0)
        fig, ax = plt.subplots(figsize=(side, side * 0.85))
    im = ax.imshow(corr.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1,
                    aspect="equal")

    # Adaptive font size + cell text format. Tuned for the typical Qt
    # canvas size (~450 px wide); cell text must fit ~30-40 px per cell.
    if n <= 4:
        fs_label, fs_cell, fmt = 11, 11, "{:.2f}"
    elif n <= 6:
        fs_label, fs_cell, fmt = 10, 8, "{:.2f}"
    elif n <= 9:
        fs_label, fs_cell, fmt = 9, 7, "{:.2f}"
    elif n <= 13:
        fs_label, fs_cell, fmt = 8, 6, "{:.2f}"
    elif n <= 18:
        fs_label, fs_cell, fmt = 7, 5, "{:.1f}"
    else:
        fs_label, fs_cell, fmt = 6, 0, "{:.2f}"   # cell text suppressed

    ax.set_xticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=40, ha="right", fontsize=fs_label)
    ax.set_yticks(range(n))
    ax.set_yticklabels(corr.index, fontsize=fs_label)
    ax.tick_params(axis="x", which="both", length=0)
    ax.tick_params(axis="y", which="both", length=0)

    if annotate and fs_cell > 0:
        # For mid/large n drop the leading zero ("0.94" -> ".94", "-0.94" -> "-.94")
        # to save horizontal space and avoid neighbour overlap.
        strip_lead = (n > 5)
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                v = corr.iat[i, j]
                if not np.isfinite(v): continue
                txt = fmt.format(v)
                if strip_lead:
                    if txt.startswith("0."):
                        txt = txt[1:]              # "0.94" -> ".94"
                    elif txt.startswith("-0."):
                        txt = "-" + txt[2:]       # "-0.94" -> "-.94"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=fs_cell,
                        color="white" if abs(v) > 0.55 else "black")
                if pvalues is not None:
                    p = pvalues.iat[i, j]
                    if i != j and np.isfinite(p) and p < 0.05:
                        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                                    fill=False, edgecolor="black",
                                                    lw=1.5))
    cbar = ax.figure.colorbar(im, ax=ax, label="correlation",
                                fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=max(7, fs_label - 1))
    if title:
        ax.set_title(title, fontsize=fs_label + 2, fontweight="bold")
    # Tight layout helps when fonts grow/shrink dramatically
    try:
        ax.figure.tight_layout()
    except Exception:
        pass
    return ax


def plot_scatter_matrix(df: pd.DataFrame, *, color: str = PALETTE["frontier"]):
    """Lower-triangle scatter matrix with histograms on the diagonal."""
    apply_style()
    cols = df.select_dtypes(include="number").columns
    n = len(cols)
    fig, axes = plt.subplots(n, n, figsize=(2.0 * n, 2.0 * n), squeeze=False)
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            ax = axes[i, j]
            if i == j:
                ax.hist(df[ci].dropna(), bins=12, color=color, edgecolor="white")
                ax.set_yticks([])
            elif i > j:
                ax.scatter(df[cj], df[ci], s=18, color=color, alpha=0.7)
            else:
                ax.axis("off"); continue
            if i == n - 1: ax.set_xlabel(cj, fontsize=8)
            if j == 0:     ax.set_ylabel(ci, fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def plot_group_comparison(values, groups, *, ax=None,
                          show_points: bool = True,
                          show_mean: bool = True,
                          title: Optional[str] = None):
    """Box-plot per group with a strip of jittered points overlay.

    The orange horizontal line in each box is the **median** (matplotlib's
    boxplot convention). When ``show_mean`` is True we additionally
    overlay a green diamond at each group's *mean* and add a legend so
    the two are not confused.
    """
    apply_style()
    df = pd.DataFrame({"v": values, "g": groups}).dropna()
    levels = sorted(df["g"].unique().tolist(), key=str)
    data = [df.loc[df["g"] == lev, "v"].to_numpy() for lev in levels]
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(5, len(levels) * 1.4), 5))
    bp = ax.boxplot(data, labels=[str(l) for l in levels], widths=0.55,
                    patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor(PALETTE["fill"]); patch.set_edgecolor(PALETTE["frontier"])
    median_color = PALETTE["highlight"]
    for med in bp["medians"]:
        med.set_color(median_color); med.set_lw(2)
    if show_points:
        rng = np.random.default_rng(0)
        for i, d in enumerate(data, start=1):
            x = rng.normal(i, 0.06, len(d))
            ax.scatter(x, d, color=PALETTE["frontier"], alpha=0.6, s=18, zorder=3)
    # Mean overlay (clearly distinguished from the median line)
    if show_mean:
        means = [float(np.mean(d)) if len(d) else float("nan") for d in data]
        xs = list(range(1, len(levels) + 1))
        ax.scatter(xs, means, marker="D", s=80,
                    color=PALETTE.get("efficient", "#2E933C"),
                    edgecolor="black", lw=1.0, zorder=5,
                    label="mean")
        # Build a tiny legend so user knows which line is which
        from matplotlib.lines import Line2D
        legend_elems = [
            Line2D([0], [0], color=median_color, lw=2, label="median"),
            Line2D([0], [0], marker="D", linestyle="",
                    markerfacecolor=PALETTE.get("efficient", "#2E933C"),
                    markeredgecolor="black", markersize=8, label="mean"),
        ]
        ax.legend(handles=legend_elems, loc="best", fontsize=9, framealpha=0.9)
    ax.set_ylabel("Value")
    ax.set_title(title or "Group comparison")
    return ax


def plot_qq(values, *, ax=None, title: Optional[str] = None):
    """Q-Q plot of values vs. a Normal distribution."""
    from scipy import stats
    apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    stats.probplot(np.asarray(values, float)[np.isfinite(values)],
                   dist="norm", plot=ax)
    ax.set_title(title or "Normal Q-Q plot")
    # restyle
    lines = ax.get_lines()
    if len(lines) >= 2:
        lines[0].set_marker("o"); lines[0].set_markerfacecolor(PALETTE["frontier"])
        lines[0].set_markeredgecolor("white"); lines[0].set_markersize(6)
        lines[1].set_color(PALETTE["highlight"]); lines[1].set_lw(2)
    return ax


def plot_coef(reg_result: Dict[str, Any], *, ax=None,
              show_constant: bool = False, title: Optional[str] = None):
    """Coefficient plot with 95 % CIs from a regression result dict."""
    apply_style()
    df = reg_result["summary_df"].copy()
    if not show_constant and "const" in df.index:
        df = df.drop("const")
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, max(3, 0.5 * len(df) + 1)))
    y = np.arange(len(df))
    # Color positive vs negative coefficients
    colors = [PALETTE["efficient"] if c >= 0 else PALETTE["inefficient"]
              for c in df["coef"]]
    err_lo = df["coef"] - df["ci_lower"]
    err_hi = df["ci_upper"] - df["coef"]
    ax.errorbar(df["coef"], y, xerr=[err_lo, err_hi], fmt="o",
                color="black", ecolor="black", elinewidth=1.5,
                capsize=4, zorder=2)
    for yi, c, col in zip(y, df["coef"], colors):
        ax.scatter(c, yi, color=col, s=80, zorder=3, edgecolor="black")
    ax.axvline(0, color="grey", linestyle="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df.index)
    ax.set_xlabel("Coefficient (95% CI)")
    ax.set_title(title or f"{reg_result.get('model', 'Regression')} coefficients")
    return ax





def plot_scatter(x, y, *, ax=None, color: str = PALETTE["frontier"],
                  trend: bool = True, point_labels=None,
                  xlabel: str = "", ylabel: str = "",
                  title: Optional[str] = None):
    """Scatter plot of two numeric vectors with optional regression line.

    Parameters
    ----------
    trend : bool
        If True, overlay an OLS regression line and report Pearson r.
    point_labels : array-like, optional
        Text labels next to each point (e.g. DMU names).
    """
    apply_style()
    x = np.asarray(x, float); y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]; y = y[mask]
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(x, y, s=42, color=color, edgecolor="white", alpha=0.85, zorder=3)
    if point_labels is not None:
        for xi, yi, lab in zip(x, y, point_labels):
            ax.annotate(str(lab), (xi, yi), xytext=(4, 4),
                        textcoords="offset points", fontsize=7, alpha=0.7)
    if trend and x.size >= 2 and np.std(x) > 0:
        b1, b0 = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, b0 + b1 * xs, color="#1A1A1A", lw=1.2,
                linestyle="--", label=f"y = {b1:.3f}x + {b0:.3f}")
        r = float(np.corrcoef(x, y)[0, 1])
        ax.text(0.02, 0.97, f"r = {r:.3f}",
                transform=ax.transAxes, va="top", ha="left",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999"))
        ax.legend(loc="best", fontsize=9)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    if title:  ax.set_title(title)
    return ax
