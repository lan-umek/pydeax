"""
02 — SBM, super-efficiency and cross-efficiency on the hospitals dataset.
"""

import matplotlib.pyplot as plt
from pydeax import sbm, super_efficiency, cross_efficiency
from pydeax.datasets import load_hospitals
from pydeax.viz import plot_efficiency_bar, dashboard


def main():
    df = load_hospitals()
    X = df[["x_doctors", "x_beds"]].to_numpy(float)
    Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
    names = df.index.tolist()

    res_sbm = sbm(X, Y, rts="vrs", orientation="non-oriented",
                  dmu_names=names,
                  input_names=["doctors", "beds"],
                  output_names=["outpatients", "inpatients"])

    res_se = super_efficiency(X, Y, orientation="input", dmu_names=names)
    res_ce = cross_efficiency(X, Y, secondary="benevolent", dmu_names=names)

    print("SBM:")
    print(res_sbm.to_frame().round(4).head())
    print("\nSuper-efficiency (CRS, input):")
    print(res_se.to_frame().sort_values("efficiency", ascending=False).round(4).head())
    print("\nCross-efficiency (avg over peers):")
    print(res_ce.to_frame().round(4).head())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plot_efficiency_bar(res_sbm, ax=axes[0], title="SBM (VRS)")
    plot_efficiency_bar(res_se, ax=axes[1], title="Super-efficiency (CRS)")
    plot_efficiency_bar(res_ce, ax=axes[2], title="Cross-efficiency (benevolent)")
    plt.tight_layout(); plt.show()

    dashboard(res_sbm, focus_dmu=0)
    plt.show()


if __name__ == "__main__":
    main()
