"""Build the golden-baseline matrix.

Iterates over every (model x dataset x parameters) combination that's
applicable, runs it through the Experiment registry, and saves a
high-precision CSV per run plus a summary index.

Outputs (under ``verification/baselines/``):
    _index.csv               -- one row per combination with status & metadata
    _records.jsonl           -- append-only record stream (allows chunked runs)
    <slug>__efficiency.csv   -- 17-digit efficiency vector if applicable
    <slug>__summary.json     -- pydeax_version, hashes, mean/min/max/n
    _failures.log            -- detailed exception trace for any combination
                                that crashed.

Usage:
    python verification/build_baselines.py
    python verification/build_baselines.py --quick
    python verification/build_baselines.py --datasets charnes1978,hospitals
    python verification/build_baselines.py --datasets airlines --append

Re-running regenerates the baselines (use intentionally; the pytest
counterpart asserts equality against committed baselines).
"""
from __future__ import annotations
import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from pydeax.experiment import Experiment   # noqa: E402

from dataset_manifest import (              # noqa: E402
    MANIFEST, cross_section_datasets, panel_datasets,
    datasets_with_intermediates, datasets_with_group,
)
from model_matrix import (                  # noqa: E402
    CROSS_SECTIONAL, PANEL, NETWORK, GROUP, RTS_TESTS,
)


# ---------------------------------------------------------------------------
# Slug generation
# ---------------------------------------------------------------------------
def _slug(model_spec: Dict[str, Any], dataset: str) -> str:
    name = model_spec["name"]
    extras = []
    for k in ("orientation", "rts", "model", "alpha", "m",
              "uncertainty_pct", "distribution", "carry_type", "window"):
        if k in model_spec:
            extras.append(f"{k[:3]}={model_spec[k]}")
    suffix = "_".join(extras) if extras else "default"
    suffix = (suffix.replace("/", "-").replace("\\", "-")
                       .replace(":", "-").replace("*", "x"))
    return f"{name}__{dataset}__{suffix}"


# ---------------------------------------------------------------------------
# Validity filters
# ---------------------------------------------------------------------------
def _is_valid(model_spec: Dict[str, Any], dataset: str,
                scope: str) -> Tuple[bool, str]:
    spec = MANIFEST[dataset]
    name = model_spec["name"]
    m = len(spec.get("inputs", []))

    if name == "two_stage_relational" and not spec.get("intermediates"):
        return False, "no intermediates"
    if name in ("ks_efficiency_test", "mannwhitney_efficiency_test",
                  "banker_group_test", "li_density_test"):
        if not spec.get("group"):
            return False, "no group column"
    if scope == "panel" and not spec.get("time"):
        return False, "no time column"
    if name == "cone_ratio_ccr" and m < 2:
        return False, "cone-ratio requires >=2 inputs"
    return True, ""


# ---------------------------------------------------------------------------
# Build experiment spec dict for the registry
# ---------------------------------------------------------------------------
def _build_experiment_spec(model_spec: Dict[str, Any], dataset: str,
                              scope: str) -> Dict[str, Any]:
    spec = MANIFEST[dataset]
    roles: Dict[str, Any] = {
        "dmu":     "DMU",
        "inputs":  list(spec["inputs"]),
        "outputs": list(spec["outputs"]),
    }
    if spec.get("intermediates"):
        roles["intermediates"] = list(spec["intermediates"])
    if spec.get("time"):
        roles["time"] = spec["time"]
    if spec.get("group"):
        roles["group"] = spec["group"]

    model = dict(model_spec)
    if model["name"] == "cone_ratio_ccr" and len(spec["inputs"]) >= 2:
        model.setdefault("V_input", [[1.0, 0.0], [0.0, 1.0]])
        model.setdefault("V_output", None)

    return {
        "name":  f"baseline_{model['name']}_{dataset}",
        "data":  {"source": "builtin", "name": dataset},
        "roles": roles,
        "model": model,
        "reproducibility": {"seed": 0},
    }


# ---------------------------------------------------------------------------
# Run one combination
# ---------------------------------------------------------------------------
def _run_one(model_spec: Dict[str, Any], dataset: str, scope: str,
              out_dir: Path) -> Dict[str, Any]:
    slug = _slug(model_spec, dataset)
    record: Dict[str, Any] = {
        "slug":     slug,
        "model":    model_spec["name"],
        "dataset":  dataset,
        "scope":    scope,
        "params":   json.dumps({k: v for k, v in model_spec.items()
                                  if k != "name"}, sort_keys=True,
                                 default=str),
    }
    is_valid, reason = _is_valid(model_spec, dataset, scope)
    if not is_valid:
        record["status"] = "skipped"
        record["reason"] = reason
        return record

    spec = _build_experiment_spec(model_spec, dataset, scope)
    t0 = time.perf_counter()
    try:
        exp = Experiment.from_dict(spec)
        result = exp.run()
    except Exception as e:
        record["status"] = "error"
        record["reason"] = f"{type(e).__name__}: {e}"
        record["traceback"] = traceback.format_exc()
        return record
    record["seconds"] = round(time.perf_counter() - t0, 4)

    eff = result.efficiency
    if eff is not None and len(eff) > 0:
        df = eff.to_frame("efficiency").copy()
        df.to_csv(out_dir / f"{slug}__efficiency.csv",
                    float_format="%.17g")
        finite = eff.dropna().replace([np.inf, -np.inf], np.nan).dropna()
        if len(finite):
            record.update({
                "n_dmus":      int(len(eff)),
                "n_finite":    int(len(finite)),
                "mean":        float(finite.mean()),
                "min":         float(finite.min()),
                "max":         float(finite.max()),
                "n_efficient": int((finite > 0.999).sum()),
            })
        else:
            record["n_dmus"]   = int(len(eff))
            record["n_finite"] = 0

    summary_payload = {
        "summary":     result.summary,
        "data_hash":   result.data_hash,
        "config_hash": result.config_hash,
        "version":     result.pydeax_version,
        "model_spec":  spec["model"],
        "dataset":     dataset,
    }
    if isinstance(result.raw, dict):
        clean = {}
        for k, v in result.raw.items():
            try:
                json.dumps(v)
                clean[k] = v
            except (TypeError, ValueError):
                if hasattr(v, "tolist"):
                    clean[k] = v.tolist()
                else:
                    clean[k] = str(v)
        summary_payload["raw"] = clean

    with open(out_dir / f"{slug}__summary.json", "w") as f:
        json.dump(summary_payload, f, indent=2, sort_keys=True, default=str)

    record["status"] = "ok"
    record["data_hash"]   = result.data_hash[:16]
    record["config_hash"] = result.config_hash[:16]
    return record


# ---------------------------------------------------------------------------
# Master loop
# ---------------------------------------------------------------------------
def build_all(out_dir: Path,
                only_models: Optional[List[str]] = None,
                only_datasets: Optional[List[str]] = None,
                quick: bool = False,
                verbose: bool = True,
                append: bool = False) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / "_records.jsonl"
    fail_log_path = out_dir / "_failures.log"
    if not append:
        # Truncate in place rather than unlinking (some filesystems --
        # OneDrive in particular -- refuse Python's unlink).
        if jsonl_path.exists():
            open(jsonl_path, "w").close()
        if fail_log_path.exists():
            open(fail_log_path, "w").close()

    cross_dsets = cross_section_datasets()
    panel_dsets = panel_datasets()
    netw_dsets  = datasets_with_intermediates()
    grp_dsets   = datasets_with_group()

    if quick:
        cross_dsets = cross_dsets[:1]
        panel_dsets = panel_dsets[:1]
        netw_dsets  = netw_dsets[:1]
        grp_dsets   = grp_dsets[:1]

    if only_datasets:
        keep = set(only_datasets)
        cross_dsets = [d for d in cross_dsets if d in keep]
        panel_dsets = [d for d in panel_dsets if d in keep]
        netw_dsets  = [d for d in netw_dsets  if d in keep]
        grp_dsets   = [d for d in grp_dsets   if d in keep]

    def _filter_models(specs):
        if not only_models:
            return specs
        keep = set(only_models)
        return [s for s in specs if s["name"] in keep]

    pairs: List[Tuple[Dict[str, Any], str, str]] = []
    for s in _filter_models(CROSS_SECTIONAL) + _filter_models(RTS_TESTS):
        for d in cross_dsets:
            pairs.append((s, d, "cross"))
    for s in _filter_models(PANEL):
        for d in panel_dsets:
            pairs.append((s, d, "panel"))
    for s in _filter_models(NETWORK):
        for d in netw_dsets:
            pairs.append((s, d, "network"))
    for s in _filter_models(GROUP):
        for d in grp_dsets:
            pairs.append((s, d, "group"))

    if verbose:
        print(f"Total combinations to try: {len(pairs)}\n")

    rows: List[Dict[str, Any]] = []
    for i, (spec, dset, scope) in enumerate(pairs, 1):
        rec = _run_one(spec, dset, scope, out_dir)
        rows.append(rec)
        clean = {k: v for k, v in rec.items() if k != "traceback"}
        with open(jsonl_path, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(clean, default=str) + "\n")

        if verbose:
            tag = {"ok": " OK ", "skipped": "SKIP",
                    "error": "FAIL"}[rec["status"]]
            extra = ""
            if rec["status"] == "ok" and "mean" in rec:
                extra = (f"  n={rec.get('n_dmus','?'):>3} "
                          f"mean={rec['mean']:.4f} "
                          f"t={rec.get('seconds',0):.2f}s")
            elif rec["status"] == "skipped":
                extra = f"  ({rec.get('reason','')})"
            elif rec["status"] == "error":
                extra = f"  {rec.get('reason','')[:80]}"
            print(f"  [{i:4d}/{len(pairs)}] {tag} {rec['slug']}{extra}")

        if rec["status"] == "error":
            with open(fail_log_path, "a", encoding="utf-8") as f:
                f.write("=" * 78 + "\n")
                f.write(f"slug:     {rec['slug']}\n")
                f.write(f"model:    {rec['model']}\n")
                f.write(f"dataset:  {rec['dataset']}\n")
                f.write(f"params:   {rec['params']}\n")
                f.write(f"reason:   {rec['reason']}\n")
                f.write("--- traceback ---\n")
                f.write(rec.get("traceback", "") + "\n")

    # Build the index from the JSONL stream so chunked runs all contribute.
    all_rows: List[Dict[str, Any]] = []
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as jf:
            for line in jf:
                line = line.strip()
                if not line:
                    continue
                try:
                    all_rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    seen: Dict[str, Dict[str, Any]] = {}
    for r in all_rows:
        seen[r["slug"]] = r
    idx = pd.DataFrame(list(seen.values()))
    idx_path = out_dir / "_index.csv"
    idx.to_csv(idx_path, index=False)

    if verbose:
        n_ok    = int((idx["status"] == "ok").sum())
        n_skip  = int((idx["status"] == "skipped").sum())
        n_fail  = int((idx["status"] == "error").sum())
        print(f"\n=== Summary ===")
        print(f"  OK:      {n_ok}")
        print(f"  SKIPPED: {n_skip}")
        print(f"  FAILED:  {n_fail}")
        print(f"  Total:   {len(idx)}")
        print(f"  Index:   {idx_path}")
        if n_fail:
            print(f"  Failures detail: {fail_log_path}")
    return idx


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(_HERE / "baselines"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--models", default="")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)

    only_m = [s.strip() for s in args.models.split(",") if s.strip()]
    only_d = [s.strip() for s in args.datasets.split(",") if s.strip()]
    out = Path(args.out)

    idx = build_all(out, only_models=only_m, only_datasets=only_d,
                       quick=args.quick, verbose=not args.quiet,
                       append=args.append)
    n_fail = int((idx["status"] == "error").sum())
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
