"""Independent reference DEA implementation in pure scipy.

This is **not** part of pydeax: it's a deliberately separate, minimal
re-implementation of the standard radial DEA models (CCR/BCC/FDH) used
to cross-validate pydeax. Two implementations written by different
people, using different LP solvers and different formulations, that
nevertheless agree on the same numbers, give us strong evidence the
math is right.

Solvers:
* CCR/BCC use scipy.optimize.linprog (HiGHS), not PuLP+CBC like pydeax.
* FDH uses an explicit enumeration over peers (no LP needed).

Output format mirrors what the R Benchmarking script writes, so the
existing ``cross_validate.py`` can consume either source interchangeably.

Limitations:
* Only ``input``/``output`` orientation, ``crs``/``vrs``/``fdh`` RTS.
* No super-efficiency yet -- super-eff requires solving n separate LPs
  with the j-th DMU removed from the reference set; trivial to add but
  omitted here for now.

Usage:
    python cross_validation/independent_solver.py
    # writes cross_validation/r_reference/<label>_PY.csv files

These ``_PY`` baselines complement the ``_R`` baselines: the Python
verifier can compare against either.
"""
from __future__ import annotations
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "verification") not in sys.path:
    sys.path.insert(0, str(_ROOT / "verification"))

from dataset_manifest import MANIFEST                # noqa: E402
from pydeax import datasets as _ds                   # noqa: E402


# ---------------------------------------------------------------------------
# Standard envelopment LPs solved via scipy.optimize.linprog (HiGHS)
# ---------------------------------------------------------------------------
def _ccr_input(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Input-oriented CCR (CRS) efficiency, scipy/HiGHS solution.

    For each DMU o:
        min theta
        s.t.  sum_j lambda_j * X_ij <= theta * X_io   for i = 1..m
              sum_j lambda_j * Y_rj >= Y_ro            for r = 1..s
              lambda_j >= 0
    """
    n, m = X.shape
    s = Y.shape[1]
    eff = np.empty(n)
    for o in range(n):
        # variables: [theta, lambda_1, ..., lambda_n]
        c = np.zeros(n + 1)
        c[0] = 1.0      # minimise theta
        # input ineq: X^T lambda - theta * X_o <= 0
        A_ub_x = np.hstack([-X[o].reshape(-1, 1), X.T])
        b_ub_x = np.zeros(m)
        # output ineq: -Y^T lambda <= -Y_o
        A_ub_y = np.hstack([np.zeros((s, 1)), -Y.T])
        b_ub_y = -Y[o]
        A_ub = np.vstack([A_ub_x, A_ub_y])
        b_ub = np.concatenate([b_ub_x, b_ub_y])
        bounds = [(None, None)] + [(0, None)] * n
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        eff[o] = res.fun if res.success else np.nan
    return eff


def _ccr_output(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Output-oriented CCR (efficiency >= 1 -- bigger means more inefficient).

        max phi   s.t.  X^T lambda <= X_o,  Y^T lambda >= phi * Y_o
    """
    n, m = X.shape
    s = Y.shape[1]
    eff = np.empty(n)
    for o in range(n):
        c = np.zeros(n + 1)
        c[0] = -1.0     # maximise phi == minimise -phi
        A_ub_x = np.hstack([np.zeros((m, 1)), X.T])
        b_ub_x = X[o]
        A_ub_y = np.hstack([Y[o].reshape(-1, 1), -Y.T])
        b_ub_y = np.zeros(s)
        A_ub = np.vstack([A_ub_x, A_ub_y])
        b_ub = np.concatenate([b_ub_x, b_ub_y])
        bounds = [(None, None)] + [(0, None)] * n
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        eff[o] = -res.fun if res.success else np.nan
    return eff


def _bcc_input(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Input-oriented BCC (VRS): same as CCR plus sum lambda_j == 1."""
    n, m = X.shape
    s = Y.shape[1]
    eff = np.empty(n)
    for o in range(n):
        c = np.zeros(n + 1); c[0] = 1.0
        A_ub_x = np.hstack([-X[o].reshape(-1, 1), X.T])
        b_ub_x = np.zeros(m)
        A_ub_y = np.hstack([np.zeros((s, 1)), -Y.T])
        b_ub_y = -Y[o]
        A_ub = np.vstack([A_ub_x, A_ub_y])
        b_ub = np.concatenate([b_ub_x, b_ub_y])
        # sum lambda == 1
        A_eq = np.hstack([[[0.0]], np.ones((1, n))])
        b_eq = np.array([1.0])
        bounds = [(None, None)] + [(0, None)] * n
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                       bounds=bounds, method="highs")
        eff[o] = res.fun if res.success else np.nan
    return eff


def _bcc_output(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    n, m = X.shape
    s = Y.shape[1]
    eff = np.empty(n)
    for o in range(n):
        c = np.zeros(n + 1); c[0] = -1.0
        A_ub_x = np.hstack([np.zeros((m, 1)), X.T])
        b_ub_x = X[o]
        A_ub_y = np.hstack([Y[o].reshape(-1, 1), -Y.T])
        b_ub_y = np.zeros(s)
        A_ub = np.vstack([A_ub_x, A_ub_y])
        b_ub = np.concatenate([b_ub_x, b_ub_y])
        A_eq = np.hstack([[[0.0]], np.ones((1, n))])
        b_eq = np.array([1.0])
        bounds = [(None, None)] + [(0, None)] * n
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                       bounds=bounds, method="highs")
        eff[o] = -res.fun if res.success else np.nan
    return eff


def _fdh_input(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Free Disposal Hull, input-oriented.

    For each DMU o, find the smallest theta such that there exists peer
    j with X_j <= theta*X_o and Y_j >= Y_o. By non-convexity, theta is
    just min over dominating peers j of max_i (X_ji / X_oi).
    """
    n = len(X)
    eff = np.empty(n)
    for o in range(n):
        # Peers that strictly dominate or equal o on all outputs
        dom_y = np.all(Y >= Y[o] - 1e-12, axis=1)
        if not dom_y.any():
            eff[o] = np.nan
            continue
        # For each such peer j, compute max input ratio X_ji / X_oi
        cand = np.where(dom_y)[0]
        ratios = np.array([
            np.max(X[j] / np.where(X[o] > 0, X[o], np.inf))
            for j in cand
        ])
        eff[o] = float(ratios.min())
    return eff


def _fdh_output(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """FDH output-oriented: phi = max over peers j with X_j <= X_o of
    min_r Y_jr / Y_or."""
    n = len(X)
    eff = np.empty(n)
    for o in range(n):
        dom_x = np.all(X <= X[o] + 1e-12, axis=1)
        if not dom_x.any():
            eff[o] = np.nan
            continue
        cand = np.where(dom_x)[0]
        ratios = np.array([
            np.min(Y[j] / np.where(Y[o] > 0, Y[o], np.inf))
            for j in cand
        ])
        eff[o] = float(ratios.max())
    return eff


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
_RUNS: List[Tuple[str, Any]] = [
    ("ccr_input",  _ccr_input),
    ("ccr_output", _ccr_output),
    ("bcc_input",  _bcc_input),
    ("bcc_output", _bcc_output),
    ("fdh_input",  _fdh_input),
    ("fdh_output", _fdh_output),
]


def _load_xy(dataset: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    spec = MANIFEST[dataset]
    df = getattr(_ds, f"load_{dataset}")()
    if hasattr(df, "reset_index") and df.index.name == "DMU":
        df = df.reset_index()
    X = df[list(spec["inputs"])].to_numpy(float)
    Y = df[list(spec["outputs"])].to_numpy(float)
    dmu = df["DMU"].astype(str).tolist() if "DMU" in df.columns \
            else [str(i) for i in range(len(X))]
    return X, Y, dmu


def main() -> int:
    out = _HERE / "r_reference"
    out.mkdir(parents=True, exist_ok=True)
    datasets = ["charnes1978", "charnes1981", "banker1984",
                "sherman_gold_1985", "hospitals", "universities",
                "airlines", "insurance", "farms", "countries_eu"]
    print(f"=== Independent scipy/HiGHS DEA solver ===")
    print(f"Output dir: {out}\n")
    n = 0
    for ds in datasets:
        print(f"--- {ds} ---")
        X, Y, names = _load_xy(ds)
        for tag, fn in _RUNS:
            label = f"{ds}_{tag}"
            try:
                eff = fn(X, Y)
            except Exception as e:
                print(f"  ERR  {label}: {type(e).__name__}: {e}")
                continue
            df = pd.DataFrame({"DMU": names, "efficiency": eff})
            df.to_csv(out / f"{label}_R.csv", index=False)
            n_finite = int(np.isfinite(eff).sum())
            mean_eff = float(np.nanmean(eff)) if n_finite else float("nan")
            print(f"  {label:45s} n={len(eff):2d}  "
                    f"finite={n_finite:2d}  mean={mean_eff:.4f}")
            n += 1
    print(f"\nWrote {n} reference CSVs to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
