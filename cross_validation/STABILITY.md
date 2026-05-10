# Numerical-stability notes

A summary of pydeax's behaviour on pathological-but-legal inputs,
verified by `tests/test_numerical_stability.py` (20 cases). The point is
not to claim pydeax is free of edge cases — it isn't — but to document
exactly **what** it handles, **how**, and **what it asks of the user**.

## What pydeax handles cleanly

| Pattern                                | Behaviour                                                  |
|----------------------------------------|------------------------------------------------------------|
| Constant input or output column        | Solved; column carries no info but doesn't break the LP    |
| Perfectly collinear inputs (x2 = 2 x1) | Solved; rank-deficient but LP feasible                     |
| Near-collinear with 1e-6 noise         | Solved within tolerance                                    |
| All identical DMUs                     | All efficient (theta = 1)                                  |
| Two clusters of identical DMUs         | Same efficiency within each cluster                        |
| n = 1 (single DMU)                     | Trivially efficient                                        |
| n <= m + s (under-determined)          | Solved; typically all DMUs efficient                       |
| n = 100 medium-size                    | Solved in <1 s on commodity CPU                            |
| Tiny positive values (1e-10..1e-9)     | SBM divides by `x_o` and works fine                        |
| Sparse zeros in inputs (CCR)           | Handled (constraint with `theta * 0 >= ...` is trivial)    |
| Returns-to-scale ordering              | `theta_CRS <= theta_NIRS, theta_NDRS <= theta_VRS` always  |

## Known limits (with workarounds)

| Pattern                                | pydeax behaviour                  | Recommended fix                          |
|----------------------------------------|-----------------------------------|------------------------------------------|
| Column scale ratio > ~1e4              | LP returns NaN; no crash          | Pre-scale: `X = X / X.std(axis=0)`       |
| Zero inputs in **standard SBM**        | Returns NaN for that DMU          | Use additive model or epsilon-shift      |
| Negative values in CCR/BCC/SBM         | Raises `ValueError("Negative...")` | Use `pydeax.rdm` or `modified_sbm`       |
| Very large n (> 5000)                  | Solver becomes slow               | Switch to HiGHS backend (planned)        |
| Multiple optima                        | LP returns *one* optimum          | Use `cross_efficiency`/`csw_*` for unique ranking |

## What this means for users

* Most real-world DEA datasets are well within the safe envelope: a
  few dozen to a few hundred DMUs, scale ratios under 1e3, no exact
  collinearity. pydeax handles those without surprises.

* If your data has **wildly different scales** (e.g. budget in EUR vs.
  staff count), normalise each column before fitting. The
  recommendation is in :func:`pydeax.preprocess.transform_normalize`.

* If your data has **negatives** (deficits, growth rates, BoP balances),
  use models in :mod:`pydeax.models.negative` (`rdm`, `modified_sbm`)
  rather than the classical CCR/BCC. The `External data` GUI dialog
  colour-codes catalog entries as `signed` / `nonneg` / `positive` to
  remind users.

* If you need **bit-exact reproducibility across machines**, prefer the
  CBC backend (default) over HiGHS — CBC's behaviour is deterministic
  on a given operating system and platform; HiGHS uses presolve
  heuristics that can vary. Use the experiment YAML system
  (:class:`pydeax.Experiment`) and verify via
  :meth:`Experiment.verify_against`.

## Test coverage

```
tests/test_numerical_stability.py     20 cases
tests/test_r_cross_validation.py       4 cases (vs R Benchmarking)
tests/test_paper_replication.py        8 cases (regression baselines)
tests/test_experiment.py              18 cases (YAML + hashes)
```

These run as part of the standard `pytest` suite and gate every
release.
