"""
05 — Fuzzy α-cut DEA and Simar-Wilson bootstrap on the Charnes 1981 data.
"""

import numpy as np
import matplotlib.pyplot as plt
from pydeax import fuzzy_alpha_cut, simar_wilson_bootstrap
from pydeax.datasets import load_charnes1981
from pydeax.viz import plot_efficiency_bar


def main():
    df = load_charnes1981()
    X = df[["x1", "x2", "x3"]].to_numpy(float)
    Y = df[["y1", "y2"]].to_numpy(float)
    names = df.index.tolist()

    # Fuzzy: ±5% triangular fuzziness around each value
    Xf = np.stack([0.95 * X, X, 1.05 * X], axis=-1)
    Yf = np.stack([0.95 * Y, Y, 1.05 * Y], axis=-1)
    res_f = fuzzy_alpha_cut(Xf, Yf, alpha=0.5, dmu_names=names)
    print("Fuzzy CCR (alpha=0.5):")
    for i, name in enumerate(names):
        print(f"  {name}: [{res_f.extra['eff_lower'][i]:.4f}, "
              f"{res_f.extra['eff_upper'][i]:.4f}], mid={res_f.efficiency[i]:.4f}")

    # Simar-Wilson bootstrap (small B for the demo; use 1000+ in practice)
    res_b = simar_wilson_bootstrap(X, Y, B=200, ci=0.95, random_state=0,
                                   dmu_names=names)
    print("\nSimar-Wilson bias-corrected scores with 95% CI:")
    for i, n in enumerate(names):
        print(f"  {n}: theta={res_b.efficiency[i]:.4f}  bc={res_b.extra['bias_corrected'][i]:.4f}  "
              f"CI=[{res_b.extra['ci_lower'][i]:.4f}, {res_b.extra['ci_upper'][i]:.4f}]")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    plot_efficiency_bar(res_f, ax=axes[0], title="Fuzzy CCR (mid)")
    plot_efficiency_bar(res_b, ax=axes[1], title="Bootstrap CCR (original)")
    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()
