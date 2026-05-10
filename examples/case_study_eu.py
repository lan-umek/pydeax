"""
========================================================================
CASE STUDY: EU 27 - macroeconomic efficiency with explainable, ML and
             causal augmentations.
========================================================================

This script doubles as the empirical illustration for the journal
paper accompanying pydeax.  It walks through the SIX novel modules:

  A. XAI        - Shapley attribution, counterfactual targets, peers
  B. ML         - DEA tree, peer embedding, cluster by inefficiency pattern
  C. Causal     - DiD on a synthetic treatment (pre/post EU policy shock)
  D. Composite  - Benefit-of-the-Doubt aggregation
  E. Report     - one-call Word/PDF report of the analysis
  F. Scenario   - what-if perturbation, Monte-Carlo robustness, repro hash

Run from the project root after `pip install -e .[all,dev]`:

    python examples/case_study_eu.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pydeax
from pydeax.datasets import load_countries_eu

print("=" * 70)
print("EU 27  -  pydeax case study  (v" + pydeax.__version__ + ")")
print("=" * 70)

# -------------------------------------------------------------------- 0. data
df = load_countries_eu().reset_index().set_index("DMU")
in_cols  = ["x_capital_pct_gdp", "x_labour_pct_pop", "x_rd_pct_gdp"]
out_cols = ["y_gdp_per_capita_kusd", "y_export_pct_gdp", "y_innovation_index"]
X = df[in_cols].to_numpy(float)
Y = df[out_cols].to_numpy(float)
names = df.index.tolist()
print(f"\nLoaded {len(df)} EU countries; {len(in_cols)} inputs, {len(out_cols)} outputs.")

# -------------------------------------------------------------------- baseline DEA
print("\n[Baseline] BCC input-oriented")
res = pydeax.bcc(X, Y, orientation="input", dmu_names=names,
                  input_names=in_cols, output_names=out_cols)
eff = pd.Series(res.efficiency, index=names, name="efficiency")
print(eff.sort_values(ascending=False).round(4).to_string())

# ============================================================== A. XAI
print("\n" + "=" * 70 + "\nA. XAI: explanations for Slovenia (SI)\n" + "=" * 70)
si_idx = names.index("SI")
shap = pydeax.xai.shap_efficiency(X, Y, dmu=si_idx,
                                    input_names=in_cols, output_names=out_cols,
                                    rts="vrs", random_state=0)
print("\nShapley attribution of inefficiency (SI):")
print(shap.round(4))

cf = pydeax.xai.counterfactual_target(X, Y, dmu=si_idx, rts="vrs",
                                        input_names=in_cols, output_names=out_cols)
print("\nCounterfactual target (SI) - smallest changes to reach the frontier:")
print(cf.round(3))

pi = pydeax.xai.peer_influence(res, dmu=si_idx, top_k=5)
print(f"\nPeer influence for SI (eff = {pi.attrs['efficiency']:.4f}):")
print(pi.round(4))

# ============================================================== B. ML
print("\n" + "=" * 70 + "\nB. ML augmentation\n" + "=" * 70)
# DEA tree explaining efficiency from contextual variables
ctx_cols = in_cols + out_cols   # use ALL macro variables (could include any df columns)
tree = pydeax.ml.dea_tree(res.efficiency, df[ctx_cols], max_depth=3)
print(f"\nDEA decision tree (R² = {tree['r2']:.3f}, depth = {tree['depth']}):")
print(tree['feature_importance'].round(3).to_string())

emb = pydeax.ml.peer_embedding(res, method="pca", random_state=0)
print(f"\nPeer embedding ({emb.attrs['method']}) - first 5 countries:")
print(emb.head().round(3))

clu = pydeax.ml.efficiency_clustering(res, k=3, random_state=0)
print(f"\nEfficiency clustering (k=3) - cluster summary:")
print(clu.attrs['cluster_summary'].round(3))

# ============================================================== C. Causal
print("\n" + "=" * 70 + "\nC. Causal: synthetic 2-period DiD\n" + "=" * 70)
# Build a synthetic post-period: 'treated' = 1 for high-R&D countries
# (proxy for some R&D policy shock); efficiency rises for treated.
rng = np.random.default_rng(0)
treated = (df["x_rd_pct_gdp"] >= df["x_rd_pct_gdp"].median()).astype(int).to_numpy()
e_pre = res.efficiency
e_post = e_pre + 0.02 * treated + 0.01 * rng.standard_normal(len(eff))
e_post = np.clip(e_post, 0, 1.05)

did = pydeax.causal.did_efficiency(e_pre, e_post, treated, dmu_names=names)
print(f"\nDiD ATT = {did['att']:+.4f}  (SE = {did['se']:.4f}, p = {did['p_value']:.4g})")
print(f"  n_treated = {did['n_treated']}, n_control = {did['n_control']}")
print(did['table'].round(4))

psm = pydeax.causal.psm_match(treated, df[in_cols], dmu_names=names, k_neighbors=2)
print(f"\nPSM matched pairs (first 5 treated):")
print(psm[psm["treated"] == 1][["propensity", "matched_to"]].head().to_string())

# ============================================================== D. Composite
print("\n" + "=" * 70 + "\nD. Composite indicator (BoD)\n" + "=" * 70)
# Use only outputs as the indicators (a standard BoD use-case)
ind_df = df[out_cols].copy()
bod = pydeax.composite.bod_composite(ind_df.to_numpy(float),
                                       dmu_names=names,
                                       indicator_names=out_cols)
print("\nTop-10 BoD composite scores (max = 1):")
print(bod.sort_values("BoD_score", ascending=False).head(10).round(4))

# ============================================================== F. Scenario
print("\n" + "=" * 70 + "\nF. Scenario: what-if R&D drops 20%\n" + "=" * 70)
rd_idx = in_cols.index("x_rd_pct_gdp")
wi = pydeax.scenario.what_if(X, Y, perturb_inputs={rd_idx: 0.80},
                                dmu_names=names, input_names=in_cols,
                                output_names=out_cols, model_fn=pydeax.bcc)
print("\nBiggest negative impact (top-5 countries):")
print(wi.sort_values("delta").head(5).round(4))

print("\n[Monte-Carlo: +/- 5% multiplicative noise, B=100]")
mc = pydeax.scenario.monte_carlo(X, Y, B=30, sigma_pct=5.0,
                                    random_state=0, dmu_names=names,
                                    model_fn=pydeax.bcc)
print(mc.head().round(4))

# Reproducibility hash
rec = pydeax.scenario.ReproRecord.from_inputs(
    X, Y, model="BCC-input-VRS",
    parameters={"orientation": "input", "rts": "vrs"},
    dataset_name="countries_eu_2022",
)
print(f"\nReproducibility hash: {rec.hash[:24]}...")

# ============================================================== E. Report
print("\n" + "=" * 70 + "\nE. Auto-report (Word + Markdown)\n" + "=" * 70)
extras = {
    "Counterfactual for Slovenia":  cf.round(3),
    "DiD effect of high R&D":       did["table"].round(4),
    "BoD top 10":                   bod.sort_values("BoD_score", ascending=False).head(10).round(4),
}
md_path = pydeax.report.generate_report(
    res, out_path="report_eu.md",
    title="EU 27 - macro-efficiency analysis",
    dataset_name="countries_eu", extras=extras)
print(f"  - Markdown: {md_path}")
try:
    docx_path = pydeax.report.generate_report(
        res, out_path="report_eu.docx",
        title="EU 27 - macro-efficiency analysis",
        dataset_name="countries_eu", extras=extras)
    print(f"  - Word:     {docx_path}")
except Exception as e:
    print(f"  - Word:     SKIPPED ({e})")

print("\nDone.")
