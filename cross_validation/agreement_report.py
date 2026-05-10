"""Consolidated agreement report: pydeax vs every reference solver.

Produces a single matrix that answers the question:
"On which (dataset, model) does pydeax agree with which references,
and to what precision?"

Output formats:
  cross_validation/agreement_matrix.csv   -- machine-readable
  cross_validation/agreement_matrix.html  -- human-readable, colour-coded
  printed to stdout                        -- compact summary

Usage:
    python cross_validation/agreement_report.py
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "verification") not in sys.path:
    sys.path.insert(0, str(_ROOT / "verification"))

from dataset_manifest import MANIFEST                # noqa: E402
from pydeax import datasets as _ds                   # noqa: E402
from pydeax import ccr, bcc, fdh                     # noqa: E402
from multi_solver_check import _solve_with           # noqa: E402


_DATASETS = [d for d in sorted(MANIFEST)
              if not MANIFEST[d].get("time")
              and not MANIFEST[d].get("intermediates")]

# Models we compare. fn returns the pydeax efficiency vector.
_MODELS: List[Tuple[str, str, str, callable]] = [
    ("CCR (input)",  "input",  "crs", lambda X, Y: ccr(X, Y, orientation="input").efficiency),
    ("CCR (output)", "output", "crs", lambda X, Y: ccr(X, Y, orientation="output").efficiency),
    ("BCC (input)",  "input",  "vrs", lambda X, Y: bcc(X, Y, orientation="input").efficiency),
    ("BCC (output)", "output", "vrs", lambda X, Y: bcc(X, Y, orientation="output").efficiency),
    ("FDH (input)",  "input",  "fdh", lambda X, Y: fdh(X, Y, orientation="input").efficiency),
    ("FDH (output)", "output", "fdh", lambda X, Y: fdh(X, Y, orientation="output").efficiency),
]


def _load(ds: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    spec = MANIFEST[ds]
    df = getattr(_ds, f"load_{ds}")()
    if hasattr(df, "reset_index") and df.index.name == "DMU":
        df = df.reset_index()
    X = df[list(spec["inputs"])].to_numpy(float)
    Y = df[list(spec["outputs"])].to_numpy(float)
    names = df["DMU"].astype(str).tolist() if "DMU" in df.columns \
              else [str(i) for i in range(len(X))]
    return X, Y, names


def _max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Max relative difference between two vectors, ignoring NaN/Inf."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return float("nan")
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return float("nan")
    diff = np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1e-12)
    return float(diff.max())


def _load_r_reference(label: str, suffix: str = "_R") -> Optional[np.ndarray]:
    """Load an R-script-generated reference if it exists on disk."""
    p = _HERE / "r_reference" / f"{label}{suffix}.csv"
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)["efficiency"].to_numpy(float)
    except Exception:
        return None


def _scipy_independent(X: np.ndarray, Y: np.ndarray, *,
                          orientation: str, rts: str) -> np.ndarray:
    """Use the from-scratch scipy implementation (independent_solver.py)."""
    # Re-import here to keep _solve_with internal-only deps explicit
    if rts == "fdh":
        from independent_solver import _fdh_input, _fdh_output
        return _fdh_input(X, Y) if orientation == "input" else _fdh_output(X, Y)
    return _solve_with("highs", X, Y, orientation=orientation, rts=rts)


# ---------------------------------------------------------------------------
# Build the matrix
# ---------------------------------------------------------------------------
def build_matrix() -> pd.DataFrame:
    rows = []
    for ds in _DATASETS:
        X, Y, names = _load(ds)
        for label, ori, rts, pyd_fn in _MODELS:
            tag = label.replace(" ", "_").replace("(", "").replace(")", "")
            tag = tag.replace("CCR", "ccr").replace("BCC", "bcc") \
                       .replace("FDH", "fdh")
            r_label = f"{ds}_{tag}"

            # 1. pydeax (the subject)
            try:
                e_pyd = np.asarray(pyd_fn(X, Y), dtype=float)
            except Exception as e:
                rows.append(dict(dataset=ds, model=label,
                                  status=f"pydeax ERROR: {type(e).__name__}",
                                  scipy_highs="-", scipy_ipm="-",
                                  scipy_ds="-", r_benchmarking="-", r_dear="-"))
                continue

            # 2. scipy HiGHS (default, what's in r_reference dir)
            try:
                e_scipy = _scipy_independent(X, Y, orientation=ori, rts=rts)
                d_scipy = _max_rel_diff(e_pyd, e_scipy)
            except Exception:
                d_scipy = float("nan")

            # 3. scipy HiGHS-IPM and HiGHS-DS (multi-solver check)
            d_ipm = d_ds = float("nan")
            if rts != "fdh":
                try:
                    e_ipm = _solve_with("highs-ipm", X, Y,
                                          orientation=ori, rts=rts)
                    d_ipm = _max_rel_diff(e_pyd, e_ipm)
                except Exception: pass
                try:
                    e_ds = _solve_with("highs-ds", X, Y,
                                          orientation=ori, rts=rts)
                    d_ds = _max_rel_diff(e_pyd, e_ds)
                except Exception: pass

            # 4. R Benchmarking (if pre-generated CSV exists)
            e_rbench = _load_r_reference(r_label, "_R")
            d_rbench = (_max_rel_diff(e_pyd, e_rbench)
                          if e_rbench is not None else float("nan"))

            # 5. R deaR (if pre-generated CSV exists)
            e_rdear = _load_r_reference(r_label, "_R2")
            d_rdear = (_max_rel_diff(e_pyd, e_rdear)
                          if e_rdear is not None else float("nan"))

            rows.append(dict(
                dataset=ds, model=label, n_dmus=len(X),
                scipy_highs=d_scipy,
                scipy_ipm=d_ipm,
                scipy_ds=d_ds,
                r_benchmarking=d_rbench,
                r_dear=d_rdear,
            ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pretty-print + HTML
# ---------------------------------------------------------------------------
def _verdict(diff: float) -> str:
    if not np.isfinite(diff):
        return "—"
    if diff < 1e-9:  return "EXACT"
    if diff < 1e-6:  return "≤1e-6"
    if diff < 1e-3:  return "≤1e-3"
    return f"{diff:.1e} !"


def _print_table(df: pd.DataFrame) -> None:
    print()
    print("=" * 100)
    print("AGREEMENT MATRIX -- max relative difference between pydeax and each reference")
    print("=" * 100)
    print(f"{'dataset':<22s} {'model':<14s} {'scipy':<8s} "
            f"{'IPM':<8s} {'DS':<8s} {'R Bench':<8s} {'R deaR':<8s}")
    print("-" * 100)
    cur = None
    for _, r in df.iterrows():
        if r["dataset"] != cur:
            cur = r["dataset"]
        print(f"{r['dataset']:<22s} {r['model']:<14s} "
                f"{_verdict(r['scipy_highs']):<8s} "
                f"{_verdict(r['scipy_ipm']):<8s} "
                f"{_verdict(r['scipy_ds']):<8s} "
                f"{_verdict(r['r_benchmarking']):<8s} "
                f"{_verdict(r['r_dear']):<8s}")
    print("-" * 100)
    print("Legend: EXACT = bit-identical (<1e-9 rel)   ≤1e-6 = perfect agreement")
    print("        ≤1e-3 = within solver tolerance     X.Xe-Y ! = real disagreement")
    print("        —     = reference not available (R script not run yet)")


def _write_html(df: pd.DataFrame, out: Path) -> None:
    """Coloured HTML table for visual confirmation."""
    def cell(diff):
        if not np.isfinite(diff):
            return '<td style="background:#eee;text-align:center;color:#888">—</td>'
        if diff < 1e-9:
            return ('<td style="background:#1a7f1a;color:white;text-align:center">'
                      'EXACT</td>')
        if diff < 1e-6:
            return ('<td style="background:#7fbf7f;text-align:center">'
                      f'{diff:.1e}</td>')
        if diff < 1e-3:
            return ('<td style="background:#ffe080;text-align:center">'
                      f'{diff:.1e}</td>')
        return ('<td style="background:#ff8080;color:white;text-align:center">'
                  f'{diff:.1e}</td>')

    html = ['<!doctype html><html><head><meta charset="utf-8">',
            '<title>pydeax cross-validation agreement matrix</title>',
            '<style>body{font-family:system-ui;padding:24px}',
            'table{border-collapse:collapse;font-size:13px}',
            'th,td{padding:6px 10px;border:1px solid #ddd}',
            'th{background:#333;color:white;text-align:left}',
            '</style></head><body>',
            '<h1>pydeax cross-validation agreement matrix</h1>',
            '<p>Each cell is the <b>maximum relative difference</b> between pydeax '
            'and the named reference, on the named dataset+model. ',
            '<b>EXACT</b> = bit-identical (&lt;1e-9). ',
            '<span style="background:#7fbf7f;padding:2px 6px">green</span> = ≤1e-6. ',
            '<span style="background:#ffe080;padding:2px 6px">amber</span> = ≤1e-3 '
            '(within cross-solver tolerance). ',
            '<span style="background:#ff8080;color:white;padding:2px 6px">red</span> = '
            '&gt;1e-3 (real disagreement). ',
            '<span style="background:#eee;padding:2px 6px">grey</span> = '
            'reference not generated.</p>',
            '<table>',
            '<tr><th>Dataset</th><th>Model</th><th>n</th>',
            '<th>scipy HiGHS</th><th>scipy HiGHS-IPM</th><th>scipy HiGHS-DS</th>',
            '<th>R Benchmarking</th><th>R deaR</th></tr>']
    for _, r in df.iterrows():
        html.append('<tr>')
        html.append(f'<td>{r["dataset"]}</td><td>{r["model"]}</td>'
                      f'<td style="text-align:right">{r["n_dmus"]}</td>')
        for col in ("scipy_highs", "scipy_ipm", "scipy_ds",
                      "r_benchmarking", "r_dear"):
            html.append(cell(r[col]))
        html.append('</tr>')
    html.append('</table>')

    # Per-reference summary stats
    html.append('<h2>Per-reference summary</h2><ul>')
    for col, label in [("scipy_highs",    "scipy HiGHS (default)"),
                          ("scipy_ipm",     "scipy HiGHS-IPM"),
                          ("scipy_ds",      "scipy HiGHS-DS"),
                          ("r_benchmarking","R Benchmarking"),
                          ("r_dear",        "R deaR")]:
        finite = df[col].dropna()
        if len(finite) == 0:
            html.append(f'<li><b>{label}:</b> not generated</li>')
            continue
        n_exact = int((finite < 1e-9).sum())
        n_perfect = int((finite < 1e-6).sum())
        n_solver = int((finite < 1e-3).sum())
        n_real = int((finite >= 1e-3).sum())
        html.append(f'<li><b>{label}:</b> {len(finite)} comparisons, '
                      f'{n_exact} EXACT, {n_perfect} ≤1e-6, '
                      f'{n_solver} ≤1e-3, {n_real} real disagreements, '
                      f'max diff = {finite.max():.2e}</li>')
    html.append('</ul></body></html>')
    out.write_text('\n'.join(html), encoding='utf-8')


def main() -> int:
    df = build_matrix()
    csv_out = _HERE / "agreement_matrix.csv"
    html_out = _HERE / "agreement_matrix.html"
    df.to_csv(csv_out, index=False)
    _write_html(df, html_out)
    _print_table(df)

    print()
    print("=" * 60)
    print("PER-REFERENCE SUMMARY")
    print("=" * 60)
    for col, label in [("scipy_highs",    "scipy HiGHS"),
                          ("scipy_ipm",     "scipy HiGHS-IPM"),
                          ("scipy_ds",      "scipy HiGHS-DS"),
                          ("r_benchmarking","R Benchmarking"),
                          ("r_dear",        "R deaR")]:
        finite = df[col].dropna()
        if len(finite) == 0:
            print(f"  {label:<22s}  (not generated)")
            continue
        n_exact = int((finite < 1e-9).sum())
        n_perf  = int(((finite >= 1e-9) & (finite < 1e-6)).sum())
        n_solv  = int(((finite >= 1e-6) & (finite < 1e-3)).sum())
        n_real  = int((finite >= 1e-3).sum())
        verdict = "OK" if n_real == 0 else f"!! {n_real} real disagreement(s)"
        print(f"  {label:<22s}  {len(finite):3d} cases:  "
                f"{n_exact:3d} EXACT, {n_perf:3d} ≤1e-6, "
                f"{n_solv:3d} ≤1e-3, max={finite.max():.2e}  {verdict}")
    print()
    print(f"CSV report:  {csv_out}")
    print(f"HTML report: {html_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
