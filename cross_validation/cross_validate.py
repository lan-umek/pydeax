"""Compare pydeax outputs against an R Benchmarking baseline.

Workflow:
1. Run ``Rscript cross_validation/run_r_benchmarking.R`` once on a
   machine with R + Benchmarking installed. This writes
   ``cross_validation/r_reference/<label>_R.csv`` for every
   (dataset, model, RTS, orientation) we cross-validate. Skip this if
   a collaborator has already committed those CSVs.

2. Run ``python cross_validation/cross_validate.py`` to compare pydeax's
   live computation against those R baselines on every shipped dataset.

Exit code 0: all comparisons within tolerance.
Exit code 1: at least one comparison failed (real bug or numerical
             drift to investigate).
Exit code 2: at least one R reference CSV missing (re-run the Rscript).

The Python side imports its dataset roles from
``verification.dataset_manifest`` so adding a new dataset only requires
editing that one file (and re-running the Rscript).
"""
from __future__ import annotations
from pathlib import Path
import argparse
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Make the project importable from the repo root
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "verification") not in sys.path:
    sys.path.insert(0, str(_ROOT / "verification"))

import pydeax                                       # noqa: E402
from pydeax import (ccr, bcc, fdh,                  # noqa: E402
                       super_efficiency)
from dataset_manifest import MANIFEST                # noqa: E402


# ---------------------------------------------------------------------------
# Cross-section datasets to compare. Subset of MANIFEST: only ones with
# valid X/Y for radial DEA (no panel, no two-stage, no group-only).
# ---------------------------------------------------------------------------
_DATASETS = [
    "charnes1978", "charnes1981", "banker1984", "sherman_gold_1985",
    "hospitals", "universities", "airlines", "insurance", "farms",
    "countries_eu",
]


# (R-script-tag, pydeax-callable, kwargs) -- must match run_r_benchmarking.R
_RADIAL_RUNS: List[Tuple[str, Any, Dict[str, Any]]] = [
    ("ccr_input",       ccr, {"orientation": "input"}),
    ("ccr_output",      ccr, {"orientation": "output"}),
    ("bcc_input",       bcc, {"orientation": "input"}),
    ("bcc_output",      bcc, {"orientation": "output"}),
    ("fdh_input",       fdh, {"orientation": "input"}),
    ("fdh_output",      fdh, {"orientation": "output"}),
]

_SUPER_RUNS: List[Tuple[str, Any, Dict[str, Any]]] = [
    ("super_ccr_input", super_efficiency,
     {"orientation": "input", "rts": "crs"}),
    ("super_bcc_input", super_efficiency,
     {"orientation": "input", "rts": "vrs"}),
]


def _load_xy(dataset: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load a bundled dataset and return (X, Y, dmu_names)."""
    spec = MANIFEST[dataset]
    from pydeax import datasets as _ds
    loader = getattr(_ds, f"load_{dataset}")
    df = loader()
    if hasattr(df, "reset_index") and df.index.name == "DMU":
        df = df.reset_index()
    X = df[list(spec["inputs"])].to_numpy(float)
    Y = df[list(spec["outputs"])].to_numpy(float)
    dmu = df["DMU"].astype(str).tolist() if "DMU" in df.columns \
            else [str(i) for i in range(len(X))]
    return X, Y, dmu


def _compare_one(label: str, dataset: str, fn, kw: Dict[str, Any], *,
                   ref_dir: Path, atol: float = 1e-6,
                   rtol: float = 1e-6) -> Dict[str, Any]:
    """Compare a single (dataset, model) pair against its R baseline."""
    ref_csv = ref_dir / f"{label}_R.csv"
    if not ref_csv.exists():
        return {"label": label, "status": "missing-r", "ref": str(ref_csv)}

    X, Y, _ = _load_xy(dataset)
    try:
        res = fn(X, Y, **kw)
        pyd = np.asarray(res.efficiency, dtype=float)
    except Exception as e:
        return {"label": label, "status": "pyd-error",
                "reason": f"{type(e).__name__}: {e}"}

    r = pd.read_csv(ref_csv)
    if "efficiency" not in r.columns:
        return {"label": label, "status": "bad-r-csv", "ref": str(ref_csv)}
    rvals = r["efficiency"].to_numpy(float)

    if len(pyd) != len(rvals):
        return {"label": label, "status": "length-mismatch",
                "n_pyd": len(pyd), "n_r": len(rvals)}

    mask = np.isfinite(pyd) & np.isfinite(rvals)
    if mask.sum() == 0:
        return {"label": label, "status": "all-nan"}
    diff = np.abs(pyd[mask] - rvals[mask])
    rel_diff = diff / np.maximum(np.abs(rvals[mask]), 1e-12)
    passed = bool(np.all((diff <= atol) | (rel_diff <= rtol)))

    return {
        "label":     label,
        "status":    "ok" if passed else "diff",
        "n":         int(mask.sum()),
        "n_total":   int(len(pyd)),
        "max_abs":   float(diff.max()),
        "mean_abs":  float(diff.mean()),
        "max_rel":   float(rel_diff.max()),
        "tolerance": {"atol": atol, "rtol": rtol},
    }


def _build_pairs():
    out = []
    for ds in _DATASETS:
        for tag, fn, kw in _RADIAL_RUNS + _SUPER_RUNS:
            out.append((f"{ds}_{tag}", ds, fn, kw))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", default=str(_HERE / "r_reference"))
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--datasets", default="")
    parser.add_argument("--out", default=str(_HERE / "cross_validate_report.csv"))
    args = parser.parse_args(argv)

    ref = Path(args.ref_dir)
    only = {s.strip() for s in args.datasets.split(",") if s.strip()}

    print("=== pydeax vs R Benchmarking cross-validation ===")
    print(f"R reference dir: {ref}")
    print(f"Tolerances:      atol={args.atol}, rtol={args.rtol}")
    print(f"pydeax version:  {pydeax.__version__}\n")

    pairs = _build_pairs()
    if only:
        pairs = [p for p in pairs if p[1] in only]
    print(f"{len(pairs)} comparisons to run.\n")

    rows = []
    n_ok = n_diff = n_missing = n_err = 0
    for label, dataset, fn, kw in pairs:
        result = _compare_one(label, dataset, fn, kw,
                                 ref_dir=ref, atol=args.atol, rtol=args.rtol)
        rows.append(dict(result, dataset=dataset))
        if result["status"] == "ok":
            print(f"  OK   {label:50s} n={result['n']:3d}  "
                    f"max|diff|={result['max_abs']:.2e}  "
                    f"max rel={result['max_rel']:.2e}")
            n_ok += 1
        elif result["status"] == "diff":
            print(f"  FAIL {label:50s} n={result['n']:3d}  "
                    f"max|diff|={result['max_abs']:.2e}  "
                    f"max rel={result['max_rel']:.2e}")
            n_diff += 1
        elif result["status"] == "missing-r":
            print(f"  SKIP {label:50s} (no R reference)")
            n_missing += 1
        else:
            print(f"  ERR  {label:50s} {result.get('reason', result['status'])}")
            n_err += 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nReport: {args.out}")

    print(f"\nSummary: {n_ok} ok, {n_diff} failing, "
            f"{n_missing} missing R refs, {n_err} errors")
    if n_diff or n_err:
        return 1
    if n_missing == len(pairs):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
