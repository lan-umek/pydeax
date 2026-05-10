# pydeax verification harness

Goal: prove the correctness of every shipped DEA model on every shipped
dataset, *without* a human ever having to inspect a number by hand.

## Strategy

Verification stacks four layers, from cheapest to slowest:

| layer | what it proves | status |
|------|---------------|--------|
| V1 — golden baselines | regression: today's outputs match yesterday's bit-for-bit | **557 baselines, 1e-9 tol** |
| V2 — math invariants | CCR ≤ BCC, super-eff ≥ 1, scale invariance, SBM idempotency, etc. | **419/420 pass, 1 known LP issue** |
| V3 — independent solver / R cross-val | two implementations (scipy/HiGHS, R Benchmarking) agree with pydeax | **60/60 pass, 1e-3 tol** |
| V4 — published-paper replication | Charnes 1978 / Banker 1984 / Sherman-Gold 1985 numbers reproduced **exactly** | **8/8 pass, including exact rationals 6/7, 12/19, 1/3, 5/6, 5/7** |

V1 is the foundation: V2/V3/V4 each compare against the same baseline
files, so a real bug surfaces in **all four** layers, while a benign
change to a model only needs the baseline regenerated once.

## Layer V1 — golden-baseline matrix

Three files do all the work:

* `dataset_manifest.py` — declares every bundled dataset's roles
  (inputs, outputs, intermediates, time, group). One source of truth.
* `model_matrix.py` — declares every (model, parameter) combo to verify.
  Adding a new model = one entry.
* `build_baselines.py` — cross-product, runs each combo through the
  `pydeax.experiment.Experiment` registry, saves the efficiency vector
  to `baselines/<slug>__efficiency.csv` at 17-significant-digit
  precision. Index of all combos lands in `baselines/_index.csv`.

The matching pytest is `tests/test_baseline_matrix.py`: it
re-runs each combo and asserts max abs diff ≤ 1e-9 against the saved
baseline. If you intentionally change a model, regenerate baselines
and commit the diff.

## Layer V3 — independent-solver cross-validation

Lives in `../cross_validation/`. Two completely separate implementations
of CCR/BCC/FDH (radial DEA) are computed and compared against pydeax:

* `cross_validation/independent_solver.py` -- a from-scratch scipy +
  HiGHS LP formulation written by a different person, no shared code
  with pydeax. Available out of the box (no R dependency).
* `cross_validation/run_r_benchmarking.R` -- R's `Benchmarking`
  package, the de facto academic reference. Requires R + Benchmarking.

Both write `_R.csv` files that `cross_validation/cross_validate.py`
consumes. If two implementations using different LP solvers and code
agree on the same number, the math is much more likely to be correct.

Matching pytest: `tests/test_cross_validation.py`. Tolerance is 1e-3
(generous, to absorb cross-solver numerical noise on near-degenerate
LPs -- see `cross_validation/NOTES.md` for the sherman_gold_1985
case study).

```
python cross_validation/independent_solver.py    # generate scipy refs
Rscript cross_validation/run_r_benchmarking.R    # optional, R refs
python cross_validation/cross_validate.py
pytest tests/test_cross_validation.py -q
```

## Layer V2 — mathematical invariants

* `invariants.py` — registry of theorems from the DEA literature
  that every implementation MUST satisfy (CCR ≤ BCC, super-eff ≥ 1,
  scale invariance, permutation invariance, …).
* `check_invariants.py` — runs every invariant on every dataset and
  writes `baselines/_invariants.csv`.

Matching pytest: `tests/test_invariants.py` (parametrised across
dataset × invariant). Real numerical issues are tracked in
`KNOWN_ISSUES.md` and marked `xfail` so they stay visible.

Run it:

```
python verification/check_invariants.py
python verification/check_invariants.py --datasets charnes1978
pytest tests/test_invariants.py -q
```

**Why this matters.** V1 (baselines) catches *regressions* — code that
quietly starts giving different numbers. V2 catches *bugs in the math
itself* — code that gives consistently wrong numbers. They are
complementary; you need both.

## Usage

Build everything (~5–10 minutes wall clock):

```
python verification/build_baselines.py
```

Smoke test (one dataset per scope, ~10 s):

```
python verification/build_baselines.py --quick
```

Subset by dataset / model / chunked append:

```
python verification/build_baselines.py --datasets charnes1978,banker1984
python verification/build_baselines.py --models ccr,bcc,sbm
python verification/build_baselines.py --datasets airlines --append
```

Then run the regression suite:

```
pytest tests/test_baseline_matrix.py -q
```

## Current coverage (V1)

13 datasets × ~45 model configs ≈ **557 baseline combinations**.

Notes:
* `simar_wilson_rts_test` is *not* in the matrix because it bootstraps
  CCR + BCC every iteration and is slow on large panels. It is verified
  by `tests/test_dea_tests.py` instead.
* The bootstrap models (`simar_wilson_bootstrap`, `order_m`) use
  small `B` for verification; reproducibility comes from the `random_state`
  seed, not from the bootstrap size.

## Adding a new model or dataset

1. Add an entry to `model_matrix.py` (or `dataset_manifest.py`).
2. Run `python verification/build_baselines.py --models <new>` (or
   `--datasets <new>`).
3. Inspect the new baseline CSV(s).
4. Commit `baselines/<new>__*.csv`, `baselines/<new>__*.json`, and
   the updated `_index.csv`.

The pytest will pick up the new combos automatically.
