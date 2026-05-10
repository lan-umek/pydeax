"""
08 — Statistični modul: korelacije, primerjave skupin, regresije.

Demo uporablja hospital dataset:
* korelacijska matrika input/output spremenljivk + efficiency
* primerjava efficient vs inefficient bolnišnic
* OLS, Tobit, Logit regresija učinkovitosti
* sensitivity (jackknife in variable importance)
* vizualizacije
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pydeax import bcc
from pydeax.datasets import load_hospitals
from pydeax.stats import (correlation_matrix, correlation_with_efficiency,
                          compare_efficient_vs_inefficient,
                          ols_efficiency, tobit_efficiency, logit_efficiency,
                          distribution_tests, jackknife, variable_importance)
from pydeax.stats.viz import (plot_correlation_heatmap, plot_group_comparison,
                              plot_qq, plot_coef)


def main():
    df = load_hospitals().reset_index().set_index("DMU")
    X = df[["x_doctors", "x_beds"]].to_numpy(float)
    Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
    res = bcc(X, Y, orientation="input",
              dmu_names=df.index.tolist(),
              input_names=["doctors", "beds"],
              output_names=["outpatients", "inpatients"])

    df["efficiency"] = res.efficiency

    # 1. Correlation matrix
    print("=" * 60); print("CORRELATION MATRIX")
    cm = correlation_matrix(df)
    print(cm["corr"].round(3))
    print("\nP-values:")
    print(cm["pvalues"].round(3))

    # 2. Correlation with efficiency
    print("=" * 60); print("CORRELATION WITH EFFICIENCY")
    cwe = correlation_with_efficiency(res.efficiency,
                                       df.drop(columns=["efficiency"]))
    print(cwe.round(4))

    # 3. Efficient vs Inefficient
    print("=" * 60); print("EFFICIENT vs INEFFICIENT (mean comparison)")
    ev = compare_efficient_vs_inefficient(res.efficiency,
                                           df.drop(columns=["efficiency"]))
    print(ev.round(4))

    # 4. OLS / Tobit / Logit on efficiency vs (doctors, beds)
    print("=" * 60); print("OLS")
    ols = ols_efficiency(res.efficiency, df[["x_doctors", "x_beds"]])
    print(ols["summary_df"].round(4))
    print(f"R² = {ols['r_squared']:.4f}")

    print("\n" + "=" * 60); print("TOBIT (right-censored at 1)")
    tob = tobit_efficiency(res.efficiency, df[["x_doctors", "x_beds"]])
    print(tob["summary_df"].round(4))

    print("\n" + "=" * 60); print("LOGIT (efficient yes/no)")
    try:
        lg = logit_efficiency(res.efficiency, df[["x_doctors", "x_beds"]])
        print(lg["summary_df"].round(4))
    except ValueError as e:
        print(f"  Could not fit logit: {e}")

    # 5. Distribution diagnostics
    print("\n" + "=" * 60); print("EFFICIENCY DISTRIBUTION")
    d = distribution_tests(res.efficiency)
    for k, v in d.items():
        if k == "ks_pairs": continue
        print(f"  {k:25s} {v}")

    # 6. Sensitivity
    print("\n" + "=" * 60); print("VARIABLE IMPORTANCE")
    vi = variable_importance(X, Y,
                              input_names=["doctors", "beds"],
                              output_names=["outpatients", "inpatients"],
                              dmu_names=df.index.tolist())
    print(vi.round(4))

    print("\n" + "=" * 60); print("JACKKNIFE (top-5 most influential to remove)")
    jk = jackknife(X, Y, dmu_names=df.index.tolist())
    print(jk.sort_values("max_abs_change", ascending=False).head().round(4))

    # 7. Plots
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    plot_correlation_heatmap(cm["corr"], pvalues=cm["pvalues"], ax=axes[0, 0])
    is_eff = (np.abs(res.efficiency - 1) < 1e-6).astype(int)
    plot_group_comparison(df["x_doctors"].to_numpy(), is_eff, ax=axes[0, 1],
                          title="Doctors: efficient vs inefficient")
    plot_qq(res.efficiency, ax=axes[1, 0], title="Q-Q plot of efficiency")
    plot_coef(ols, ax=axes[1, 1])
    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()
