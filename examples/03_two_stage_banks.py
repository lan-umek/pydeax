"""
03 — Two-stage DEA on the synthetic banks dataset (Kao-Hwang relational).
"""

import matplotlib.pyplot as plt
from pydeax import two_stage_relational
from pydeax.datasets import load_banks
from pydeax.viz import plot_efficiency_bar, plot_network_diagram


def main():
    df = load_banks()
    X = df[["x_deposits", "x_labour"]].to_numpy(float)
    Z = df[["z_loans"]].to_numpy(float)
    Y = df[["y_revenue"]].to_numpy(float)
    names = df.index.tolist()

    res = two_stage_relational(X, Z, Y, dmu_names=names,
                               input_names=["deposits", "labour"],
                               intermediate_names=["loans"],
                               output_names=["revenue"])
    print(res.to_frame().round(4))
    print("\nStage-1 (deposits+labour → loans) efficiency:")
    for n, e in zip(names, res.extra["stage1_efficiency"]):
        print(f"  {n}: {e:.4f}")
    print("\nStage-2 (loans → revenue) efficiency:")
    for n, e in zip(names, res.extra["stage2_efficiency"]):
        print(f"  {n}: {e:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    plot_efficiency_bar(res, ax=axes[0], title="Two-stage overall efficiency")
    plot_network_diagram([
        {"X": X, "out_links": {1: Z}},
        {"Y": Y, "in_links": {0: Z}},
    ], ax=axes[1])
    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()
