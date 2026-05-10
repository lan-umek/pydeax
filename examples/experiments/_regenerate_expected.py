"""Regenerate every expected_efficiency CSV from the YAMLs.

Run after intentionally changing an algorithm or adding a new YAML.
The committed CSVs become the new baseline.

    cd <repo root>
    python examples/experiments/_regenerate_expected.py

Skips models that don't return a per-DMU efficiency vector (e.g.
Malmquist, which returns a per-period productivity matrix).
"""
from pathlib import Path
from pydeax import Experiment

here = Path(__file__).parent
out_dir = here / "expected"
out_dir.mkdir(exist_ok=True)

yamls = sorted(here.glob("*.yaml"))
n_done = n_skip = 0
for y in yamls:
    exp = Experiment.from_yaml(str(y))
    res = exp.run()
    if res.efficiency is None:
        print(f"{y.stem}: SKIP (no efficiency vector)")
        n_skip += 1
        continue
    expected_path = out_dir / (y.stem + "_expected.csv")
    exp.save(str(expected_path))
    print(f"{y.stem}: n={len(res.efficiency)}, "
           f"mean={res.efficiency.mean():.4f}  ->  {expected_path}")
    n_done += 1
print(f"\nDone: {n_done} regenerated, {n_skip} skipped.")
