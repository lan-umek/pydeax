"""
04 — Malmquist productivity index across 4 simulated periods.
"""

import numpy as np
import matplotlib.pyplot as plt
from pydeax import malmquist
from pydeax.viz import plot_malmquist


def main():
    rng = np.random.default_rng(42)
    n = 8
    T = 4
    panel_x = []
    panel_y = []
    base_x = rng.uniform(2, 6, size=(n, 2))
    base_y = rng.uniform(2, 6, size=(n, 1))
    for t in range(T):
        panel_x.append(base_x * rng.uniform(0.92, 1.05, size=(n, 2)))
        panel_y.append(base_y * (1.04 ** t) * rng.uniform(0.95, 1.10, size=(n, 1)))

    res = malmquist(panel_x, panel_y,
                    dmu_names=[f"DMU{i+1}" for i in range(n)],
                    period_names=[f"{t+2020}-{t+2021}" for t in range(T - 1)])
    print(res.to_frame().round(4))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plot_malmquist(res, kind="mi", ax=axes[0])
    plot_malmquist(res, kind="ec", ax=axes[1])
    plot_malmquist(res, kind="tc", ax=axes[2])
    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()
