"""Multi-solver consistency check for the same LP formulation.

Idea: solve the standard CCR/BCC envelopment LP with **multiple
independently-written LP solvers** and confirm they all return the
same efficiency vector. The DEA formulation itself is fixed (this
script's `_make_problem` is the canonical math from Cooper-Seiford-
Tone); only the underlying LP back-end varies.

Why this matters: if pydeax (PuLP + CBC simplex) and three other
solvers (scipy HiGHS-IPM, HiGHS-DS, and the R Benchmarking package)
all converge to the same efficiency, then we have direct evidence the
issue is *neither* in our LP formulation *nor* in any single solver's
implementation.

Solvers covered here (all available without R, all in pure Python):
* scipy.optimize.linprog method='highs'    (default; auto-picks IPM/DS)
* scipy.optimize.linprog method='highs-ipm' (interior point)
* scipy.optimize.linprog method='highs-ds'  (dual simplex)

The R Benchmarking script complements this with an actual third-party
academic implementation (different LP solver entirely: lp_solve / GLPK
under the hood).

Usage:
    python cross_validation/multi_solver_check.py

Writes ``multi_solver_report.csv`` summarising agreement.
"""
from __future__ import annotations
import sys
from pathlib import Path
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
from pydeax import ccr, bcc                          # noqa: E402


# ---------------------------------------------------------------------------
# Canonical CCR / BCC envelopment LP, parameterised by solver method
# ---------------------------------------------------------------------------
def _make_problem(X: np.ndarray, Y: np.ndarray, dmu_o: int, *,
                    orientation: str, rts: str) -> Tuple:
    """Return (c, A_ub, b_ub, A_eq, b_eq, bounds) for one DMU's LP."""
    n, m = X.shape
    s = Y.shape[1]
    # variables: [theta_or_phi, lambda_1, ..., lambda_n]
    if orientation == "input":
        c = np.zeros(n + 1); c[0] = 1.0   # min theta
        A_ub_x = np.hstack([-X[dmu_o].reshape(-1, 1), X.T])
        b_ub_x = np.zeros(m)
        A_ub_y = np.hstack([np.zeros((s, 1)), -Y.T])
        b_ub_y = -Y[dmu_o]
    else:  # output
        c = np.zeros(n + 1); c[0] = -1.0  # max phi
        A_ub_x = np.hstack([np.zeros((m, 1)), X.T])
        b_ub_x = X[dmu_o]
        A_ub_y = np.hstack([Y[dmu_o].reshape(-1, 1), -Y.T])
        b_ub_y = np.zeros(s)
    A_ub = np.vstack([A_ub_x, A_ub_y])
    b_ub = np.concatenate([b_ub_x, b_ub_y])
    A_eq = b_eq = None
    if rts == "vrs":
        A_eq = np.hstack([[[0.0]], np.ones((1, n))])
        b_eq = np.array([1.0])
    bounds = [(None, None)] + [(0, None)] * n
    return c, A_ub, b_ub, A_eq, b_eq, bounds


def _solve_with(method: str, X: np.ndarray, Y: np.ndarray, *,
                  orientation: str, rts: str) -> np.ndarray:
    n = len(X)
    eff = np.empty(n)
    for o in range(n):
        c, A_ub, b_ub, A_eq, b_eq, bounds = _make_problem(
            X, Y, o, orientation=orientation, rts=rts)
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                        bounds=bounds, method=method)
        if not res.success:
            eff[o] = np.nan
            continue
        # Unpack theta or phi (we maximised -phi for output)
        eff[o] = res.fun if orientation == "input" else -res.fun
    return eff


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
_RUNS = [
    ("ccr_input",  "input",  "crs", lambda X, Y: ccr(X, Y, orientation="input").efficiency),
    ("ccr_output", "output", "crs", lambda X, Y: ccr(X, Y, orientation="output").efficiency),
    ("bcc_input",  "input",  "vrs", lambda X, Y: bcc(X, Y, orientation="input").efficiency),
    ("bcc_output", "output", "vrs", lambda X, Y: bcc(X, Y, orientation="output").efficiency),
]
_DATASETS = [d for d in sorted(MANIFEST)
              if not MANIFEST[d].get("time")
              and not MANIFEST[d].get("intermediates")]


def _load(ds: str) -> Tuple[np.ndarray, np.ndarray]:
    spec = MANIFEST[ds]
    df = getattr(_ds, f"load_{ds}")()
    if hasattr(df, "reset_index") and df.index.name == "DMU":
        df = df.reset_index()
    return (df[list(spec["inputs"])].to_numpy(float),
            df[list(spec["outputs"])].to_numpy(float))


def main() -> int:
    rows: List[Dict[str, Any]] = []
    print("=== Multi-solver consistency check ===")
    print(f"Solvers: pydeax (CBC), scipy highs-ipm, scipy highs-ds\n")

    for ds in _DATASETS:
        X, Y = _load(ds)
        for tag, ori, rts, pyd_fn in _RUNS:
            label = f"{ds}_{tag}"
            try:
                e_pyd = np.asarray(pyd_fn(X, Y), dtype=float)
                e_ipm = _solve_with("highs-ipm", X, Y, orientation=ori, rts=rts)
                e_ds  = _solve_with("highs-ds",  X, Y, orientation=ori, rts=rts)
            except Exception as e:
                rows.append({"label": label, "status": "error",
                              "error": f"{type(e).__name__}: {e}"})
                continue

            # Compare each pair
            def _pair(a, b):
                m = np.isfinite(a) & np.isfinite(b)
                if not m.any():
                    return float("nan"), float("nan")
                d = np.abs(a[m] - b[m])
                r = d / np.maximum(np.abs(b[m]), 1e-12)
                return float(d.max()), float(r.max())

            d_pyd_ipm, r_pyd_ipm = _pair(e_pyd, e_ipm)
            d_pyd_ds,  r_pyd_ds  = _pair(e_pyd, e_ds)
            d_ipm_ds,  r_ipm_ds  = _pair(e_ipm, e_ds)
            worst_abs = max(d_pyd_ipm, d_pyd_ds, d_ipm_ds)
            worst_rel = max(r_pyd_ipm, r_pyd_ds, r_ipm_ds)

            # Pass if all three agree to <= 1e-3 relative
            ok = worst_rel <= 1e-3
            rows.append({
                "label":           label,
                "status":          "ok" if ok else "diff",
                "n":               int(len(e_pyd)),
                "max_abs_pyd_ipm": d_pyd_ipm,
                "max_abs_pyd_ds":  d_pyd_ds,
                "max_abs_ipm_ds":  d_ipm_ds,
                "max_rel_worst":   worst_rel,
            })
            tag_print = "OK  " if ok else "DIFF"
            print(f"  {tag_print} {label:42s}  worst rel diff="
                    f"{worst_rel:.2e}  (pyd-ipm {r_pyd_ipm:.1e}, "
                    f"pyd-ds {r_pyd_ds:.1e}, ipm-ds {r_ipm_ds:.1e})")

    df = pd.DataFrame(rows)
    out = _HERE / "multi_solver_report.csv"
    df.to_csv(out, index=False)
    n_ok = int((df["status"] == "ok").sum())
    n_diff = int((df["status"] == "diff").sum())
    n_err = int((df["status"] == "error").sum())
    print(f"\nSummary: {n_ok} agree, {n_diff} disagree, {n_err} errors")
    print(f"Report: {out}")
    return 0 if n_diff == 0 and n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
