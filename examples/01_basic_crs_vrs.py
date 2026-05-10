"""
01 — Basic CCR (CRS) and BCC (VRS) on the Charnes-Cooper-Rhodes (1981) data.

Run:
    python examples/01_basic_crs_vrs.py
"""

import matplotlib.pyplot as plt
from pydeax import ccr, bcc
from pydeax.datasets import load_charnes1981
from pydeax.viz import plot_efficiency_bar, plot_efficiency_box


def main():
    df = load_charnes1981()
    print(f"Loaded {len(df)} schools.\n")

    X = df[["x1", "x2", "x3", "x4", "x5"]].to_numpy(float)
    Y = df[["y1", "y2", "y3"]].to_numpy(float)

    res_crs = ccr(X, Y, orientation="input", dmu_names=df.index.tolist(),
                  input_names=["x1", "x2", "x3", "x4", "x5"],
                  output_names=["y1", "y2", "y3"])
    res_vrs = bcc(X, Y, orientation="input", dmu_names=df.index.tolist(),
                  input_names=["x1", "x2", "x3", "x4", "x5"],
                  output_names=["y1", "y2", "y3"])

    print("CCR (CRS) results:")
    print(res_crs.to_frame().round(4))
    print("\nBCC (VRS) results (with RTS classification):")
    print(res_vrs.to_frame().round(4))

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    plot_efficiency_bar(res_crs, ax=axes[0], title="CCR (CRS)")
    plot_efficiency_bar(res_vrs, ax=axes[1], title="BCC (VRS)")
    plt.tight_layout(); plt.show()

    fig2, ax2 = plt.subplots()
    plot_efficiency_box([res_crs, res_vrs], labels=["CCR", "BCC"], ax=ax2)
    plt.show()


if __name__ == "__main__":
    main()
