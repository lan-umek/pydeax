"""LLM-powered advisors for DEA workflows.

Builds on the existing ``client.py`` (OpenAI-compatible chat API) with
four high-value tools:

* :func:`suggest_model`    - inspect data shape / signs / panel-ness and
                              recommend an appropriate DEA model.
* :func:`explain_peer`     - natural-language explanation of *why* a DMU
                              is inefficient and which peers it should
                              learn from.
* :func:`describe_dataset` - Biblium-like dataset summary: structure,
                              column meanings, suggested DEA roles.
* :func:`generate_yaml`    - turn an English request ("Run BCC input
                              on hospitals") into a valid pydeax
                              experiment YAML.

All functions need a configured :class:`AISettings` (or read defaults
from ``QSettings`` via the GUI's AI dialog).
"""
from __future__ import annotations
from typing import Optional, Dict, Any, List
import json
import numpy as np
import pandas as pd

from .client import AISettings, chat_complete


# ---------------------------------------------------------------------------
# 1.1 - suggest a model
# ---------------------------------------------------------------------------
_SUGGEST_PROMPT = """\
You are a DEA modelling expert. A user has the following data:

* Number of DMUs: {n}
* Number of inputs: {m}, output: {s}
* Negative values present: {has_neg}
* Missing values present: {has_nan}
* Panel data (multiple time periods per DMU): {is_panel}
* Variables look like rates / shares (all in [0,1]): {looks_like_rates}
* Inputs heavily correlated (max |r| > 0.95): {high_corr}
* Suspected outliers (|z| > 4 anywhere): {has_outliers}

Available model families in pydeax:
    radial      - ccr (CRS), bcc (VRS), nirs, ndrs, fdh
    non-radial  - additive, sbm, ddf, russell, erm
    super-eff   - super_efficiency, super_sbm
    extensions  - cross_efficiency, csw_aggregate, csw_max_min,
                  game_cross_efficiency, undesirable_sz,
                  weight_restrictions
    negatives   - rdm, modified_sbm
    panel       - malmquist, hicks_moorsteen, fare_primont,
                  window_analysis, dynamic_dea, dynamic_sbm
    multi-stage - two_stage_relational, three_stage, network_sbm
    fuzzy/stoch - fuzzy_alpha_cut, simar_wilson_bootstrap, chance_constrained
    robust      - order_m, order_alpha, conditional_order_m,
                  conditional_order_alpha
    planning    - inverse_input_change, inverse_output_change,
                  centralized_input, centralized_output,
                  goal_programming_dea
    advanced    - imprecise_dea, super_efficiency_ap, dual_frontier,
                  cone_ratio_ccr, categorical_dea

Recommend ONE primary model + 1-2 alternatives, each with one short
sentence justifying the pick. Format your answer as plain text, max
8 lines. Do not include a YAML or code block - just the recommendation.
"""


def suggest_model(inputs, outputs, *,
                    is_panel: bool = False,
                    settings: Optional[AISettings] = None,
                    extra_context: str = "") -> str:
    """Inspect the data and ask the LLM which DEA model fits best.

    Returns the LLM's plain-text recommendation.
    """
    X = np.asarray(inputs, float)
    Y = np.asarray(outputs, float)
    if X.ndim == 1: X = X.reshape(-1, 1)
    if Y.ndim == 1: Y = Y.reshape(-1, 1)
    n, m = X.shape; s = Y.shape[1]
    has_neg = bool((X < 0).any() or (Y < 0).any())
    has_nan = bool(np.isnan(X).any() or np.isnan(Y).any())
    looks_rates = bool((X.min() >= 0).all() and (X.max() <= 1).all()
                         and (Y.min() >= 0).all() and (Y.max() <= 1).all())
    # Correlation
    high_corr = False
    if X.shape[1] > 1:
        try:
            c = np.corrcoef(X.T)
            np.fill_diagonal(c, 0)
            high_corr = bool(np.nanmax(np.abs(c)) > 0.95)
        except Exception:
            pass
    # Outlier
    z = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-9)
    has_outliers = bool(np.nanmax(np.abs(z)) > 4)
    prompt = _SUGGEST_PROMPT.format(
        n=n, m=m, s=s,
        has_neg=str(has_neg), has_nan=str(has_nan),
        is_panel=str(is_panel),
        looks_like_rates=str(looks_rates),
        high_corr=str(high_corr),
        has_outliers=str(has_outliers))
    if extra_context:
        prompt += f"\n\nAdditional context from the user:\n{extra_context}"
    return chat_complete(prompt, settings=settings)


# ---------------------------------------------------------------------------
# 1.2 - explain peer (per-DMU coaching)
# ---------------------------------------------------------------------------
_PEER_PROMPT = """\
You are a management consultant explaining a Data Envelopment Analysis
result to the manager of "{dmu_name}".

The DMU's current efficiency score is {eff:.4f} (model: {model}).
Inputs and outputs:
{io_table}

The benchmark peers (lambdas) are:
{peer_table}

Slacks (potential reductions in input / increases in output):
{slack_table}

Please write 4-6 sentences explaining:
1. Where {dmu_name} stands relative to the frontier (efficient / not).
2. Which peers it should benchmark against and *why* (what they do better).
3. The two largest improvement opportunities (specific numbers).
4. One concrete management recommendation.

Keep tone direct and constructive. Avoid jargon when possible.
"""


def explain_peer(result, dmu_index: int, *,
                   X=None, Y=None,
                   settings: Optional[AISettings] = None,
                   max_peers: int = 5) -> str:
    """Generate a natural-language explanation of one DMU's efficiency.

    Parameters
    ----------
    result : DEAResult
        Must have .efficiency, .lambdas, .slacks_input/output, .dmu_names.
    dmu_index : int
    X, Y : array-like, optional
        Original input/output matrices (used to print actual values).
    settings : AISettings, optional
    max_peers : int
        Limit how many peers to list in the prompt.
    """
    o = int(dmu_index)
    eff = float(result.efficiency[o])
    name = (result.dmu_names[o] if result.dmu_names is not None
              else f"DMU {o+1}")
    in_names = result.input_names or [f"x{i+1}"
                                          for i in range(getattr(result.slacks_input, 'shape', (0, 0))[1] if result.slacks_input is not None else 0)]
    out_names = result.output_names or []

    # I/O table
    io_lines = []
    if X is not None and Y is not None:
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        for i, c in enumerate(in_names):
            io_lines.append(f"  input  {c}: {X[o, i]:.3f}")
        for r, c in enumerate(out_names):
            io_lines.append(f"  output {c}: {Y[o, r]:.3f}")
    io_table = "\n".join(io_lines) if io_lines else "(not supplied)"

    # Peers
    peer_lines = []
    if result.lambdas is not None:
        L = np.asarray(result.lambdas, float)[o]
        peer_idx = np.argsort(-L)[:max_peers]
        for j in peer_idx:
            if L[j] < 1e-4: continue
            pname = (result.dmu_names[j] if result.dmu_names is not None
                       else f"DMU {j+1}")
            peer_lines.append(f"  {pname}  (lambda = {L[j]:.3f})")
    peer_table = "\n".join(peer_lines) if peer_lines else "(no peer information)"

    # Slacks
    slack_lines = []
    if result.slacks_input is not None:
        s_in = np.asarray(result.slacks_input, float)[o]
        for i, c in enumerate(in_names):
            if abs(s_in[i]) > 1e-6:
                slack_lines.append(f"  input  {c}: reduce by {s_in[i]:.3f}")
    if result.slacks_output is not None:
        s_out = np.asarray(result.slacks_output, float)[o]
        for r, c in enumerate(out_names):
            if abs(s_out[r]) > 1e-6:
                slack_lines.append(f"  output {c}: grow by {s_out[r]:.3f}")
    slack_table = ("\n".join(slack_lines) if slack_lines
                     else "(no slacks - DMU is on the frontier)")

    prompt = _PEER_PROMPT.format(
        dmu_name=name, eff=eff,
        model=result.model or "unspecified",
        io_table=io_table, peer_table=peer_table,
        slack_table=slack_table)
    return chat_complete(prompt, settings=settings)


# ---------------------------------------------------------------------------
# 1.3 - describe dataset (Biblium-like)
# ---------------------------------------------------------------------------
_DATASET_PROMPT = """\
You are a data analyst summarising a dataset for a DEA study.

Dataset shape: {n} rows x {m} columns
Column names and types:
{cols}
Numeric column statistics:
{stats}

First 5 rows:
{head}

Please write a 4-6 sentence summary covering:
1. What the dataset appears to represent (DMU type, time scope, geography).
2. Suggested DEA roles for each column (DMU label, inputs, outputs,
   intermediates, time, environment).
3. Any data-quality red flags (missing values, scale extremes, suspected
   coding issues).
4. One specific DEA model recommendation with rationale.

Be concrete. Cite actual column names. Avoid generic advice.
"""


def describe_dataset(df: pd.DataFrame, *,
                       context: str = "",
                       settings: Optional[AISettings] = None) -> str:
    """Biblium-style dataset summariser. Returns plain text."""
    cols = "\n".join(f"  - {c} ({df[c].dtype})" for c in df.columns)
    num = df.select_dtypes(include="number")
    stats = (num.describe().T[["count", "mean", "std", "min", "max"]]
                .round(3).to_string() if not num.empty else "(no numeric columns)")
    head = df.head(5).to_string()
    prompt = _DATASET_PROMPT.format(
        n=len(df), m=len(df.columns),
        cols=cols, stats=stats, head=head)
    if context:
        prompt += f"\n\nUser-supplied context:\n{context}"
    return chat_complete(prompt, settings=settings)


# ---------------------------------------------------------------------------
# 1.5 - YAML generator
# ---------------------------------------------------------------------------
_YAML_PROMPT = """\
You are converting a natural-language analysis request into a valid
pydeax experiment YAML.

User request:
{request}

Available data:
{data_info}

Output ONLY a valid YAML document conforming to this schema:

    name: <short label>
    description: <one sentence>
    data:
      source: builtin       # or csv / xlsx
      name: <dataset_name>  # for builtin
      # path: <file path>   # for csv / xlsx
    roles:
      dmu: <column>
      inputs: [<col>, ...]
      outputs: [<col>, ...]
      time: <column>             # only if panel
      intermediates: [<col>, ...] # only if multi-stage / dynamic
      conditions: [<col>, ...]    # only for conditional efficiency
      group: <column>             # only for group hypothesis tests
    model:
      name: <model_name>     # see below
      orientation: input|output|non-oriented
      rts: crs|vrs|nirs|ndrs
      # other model-specific kwargs (alpha, B, dmu_index, target_outputs, ...)
    output:
      format: csv|xlsx|json|html
      path: results/<name>.csv

Valid model names:
    ccr, bcc, nirs, ndrs, fdh, additive, sbm, ddf, russell, erm,
    super_efficiency, super_sbm, cross_efficiency, game_cross_efficiency,
    csw_aggregate, csw_max_min, rdm, modified_sbm,
    order_m, order_alpha, conditional_order_m, conditional_order_alpha,
    malmquist, hicks_moorsteen, fare_primont, window_analysis,
    dynamic_dea, dynamic_sbm, two_stage_relational, three_stage,
    fuzzy_alpha_cut, simar_wilson_bootstrap,
    inverse_input_change, inverse_output_change, inverse_target_outputs,
    centralized_input, centralized_output, goal_programming_dea,
    imprecise_dea, super_efficiency_ap, dual_frontier, cone_ratio_ccr,
    categorical_dea, banker_rts_test, simar_wilson_rts_test,
    banker_group_test, ks_efficiency_test, mannwhitney_efficiency_test,
    li_density_test

Output only the YAML - no surrounding text, no markdown fences.
"""


def generate_yaml(request: str, df: Optional[pd.DataFrame] = None, *,
                    builtin_dataset_name: Optional[str] = None,
                    settings: Optional[AISettings] = None) -> str:
    """Convert an English analysis request into a pydeax experiment YAML.

    Parameters
    ----------
    request : str
        Plain-English description of the analysis the user wants.
    df : DataFrame, optional
        Currently-loaded data; helps the LLM pick correct column names.
    builtin_dataset_name : str, optional
        If set, recommend ``data.source: builtin``.
    settings : AISettings, optional

    Returns
    -------
    str
        YAML text. Caller should validate with
        :class:`pydeax.Experiment.from_yaml`.
    """
    data_info_parts = []
    if builtin_dataset_name:
        data_info_parts.append(f"Built-in dataset name: {builtin_dataset_name}")
    if df is not None:
        data_info_parts.append(f"DataFrame shape: {df.shape}")
        data_info_parts.append("Columns: " +
                                  ", ".join(f"{c} ({df[c].dtype})"
                                             for c in df.columns))
    data_info = "\n".join(data_info_parts) or "(no data context provided)"
    prompt = _YAML_PROMPT.format(request=request, data_info=data_info)
    yaml_text = chat_complete(prompt, settings=settings)
    # Strip markdown fences if present
    yaml_text = yaml_text.strip()
    if yaml_text.startswith("```"):
        lines = yaml_text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        yaml_text = "\n".join(lines)
    return yaml_text


__all__ = ["suggest_model", "explain_peer",
           "describe_dataset", "generate_yaml"]
