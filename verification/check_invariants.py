"""Run all DEA mathematical invariants on every bundled dataset.

For each (dataset, invariant) pair, we either pass (theorem holds within
LP tolerance) or fail (a real bug). Failures are written to
``baselines/_invariants.csv`` and printed in summary.

Usage:
    python verification/check_invariants.py
    python verification/check_invariants.py --datasets charnes1978,banker1984
    python verification/check_invariants.py --quiet
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from pydeax import datasets as _ds                      # noqa: E402
from dataset_manifest import MANIFEST                    # noqa: E402
from invariants import run_all                           # noqa: E402


def _load(dataset: str):
    """Load a bundled dataset and return (X, Y) per the manifest."""
    spec = MANIFEST[dataset]
    loader = getattr(_ds, f"load_{dataset}")
    df = loader()
    if hasattr(df, "reset_index") and df.index.name == "DMU":
        df = df.reset_index()
    X = df[list(spec["inputs"])].to_numpy(float)
    Y = df[list(spec["outputs"])].to_numpy(float)
    return X, Y


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="",
                     help="comma-separated subset; default = all")
    p.add_argument("--out", default=str(_HERE / "baselines" / "_invariants.csv"))
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--append", action="store_true",
                     help="merge with existing CSV instead of overwriting")
    args = p.parse_args(argv)

    targets = ([s.strip() for s in args.datasets.split(",") if s.strip()]
               or sorted(MANIFEST))
    # Skip the panel dataset for now (invariants are written for cross-section
    # data; panel needs different invariants of its own).
    targets = [d for d in targets if not MANIFEST[d].get("time")]

    all_rows = []
    for dset in targets:
        if not args.quiet:
            print(f"--- {dset} ---")
        try:
            X, Y = _load(dset)
        except Exception as e:
            print(f"  load failed: {e}")
            continue
        rows = run_all(X, Y, dataset_name=dset)
        all_rows.extend(rows)
        if not args.quiet:
            n_ok = sum(1 for r in rows if r["ok"])
            n_fail = len(rows) - n_ok
            print(f"  invariants: {n_ok}/{len(rows)} pass; {n_fail} violated")
            for r in rows:
                if not r["ok"]:
                    print(f"    FAIL  {r['name']}  -- {r['detail']}")

    if not all_rows:
        print("No datasets processed.")
        return 1

    df = pd.DataFrame(all_rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.append and Path(args.out).exists():
        prior = pd.read_csv(args.out)
        # Drop datasets we just re-ran from the prior data
        prior = prior[~prior["dataset"].isin(df["dataset"].unique())]
        df = pd.concat([prior, df], ignore_index=True)
    df.to_csv(args.out, index=False)

    n_total = len(df)
    n_ok = int(df["ok"].sum())
    n_fail = n_total - n_ok

    print()
    print("=" * 60)
    print(f"INVARIANT SUMMARY: {n_ok}/{n_total} pass, {n_fail} violated")
    print(f"Detail written to {args.out}")
    if n_fail:
        print()
        print("Top violations (sorted by magnitude):")
        worst = df[~df["ok"]].sort_values("max_violation",
                                           ascending=False).head(20)
        for _, r in worst.iterrows():
            print(f"  {r['dataset']:<22s} {r['name']:<45s} "
                    f"{r['max_violation']:.3e}  -- {r['detail']}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
