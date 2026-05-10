# Verification — results

Snapshot of the verification harness as of `v0.1.0`.

## Summary

```
V1 Golden baselines   :  557 / 557  pass
V2 Invariants         :  420 / 420  pass
V3 Cross-solver       :   60 /  60  pass
V4 Paper replication  :    8 /   8  pass  (exact rationals to 1e-12)
                       ─────────────
TOTAL                 : 1045 / 1045
```

A cleaner status badge is in [`docs/assets/verification_status.svg`](https://github.com/lan-umek/pydeax/blob/main/docs/assets/verification_status.svg) and embedded in the README.

## Past issues — all fixed

### #100 — CSW max-min and aggregate efficiency could exceed 1

**Symptom.** On the universities dataset at extreme input/output scales, `csw_max_min` and `csw_aggregate` returned scores up to $1.022$.

**Cause.** Numerical instability in the LP — large constraint coefficients caused HiGHS to terminate with a slightly infeasible primal-dual gap.

**Fix.** `pydeax/models/csw.py` now rescales each column to unit range before solving and rescales the result back, plus a defensive clip-and-warn at the end. All CSW invariants pass.

### #103 — CCR not scale-invariant at extreme magnitudes

**Symptom.** Multiplying inputs by 100 changed CCR efficiency by up to $10^{-4}$ — small but non-zero.

**Cause.** Same family of issues as #100, in the radial LP solver.

**Fix.** `pydeax/models/radial.py` adopted the same column-rescaling pattern. Slacks are back-transformed to original units before being returned. Scale invariance now holds to within $10^{-12}$.

### Sherman & Gold 1985 — `csw_max_min` reported "infeasible"

**Symptom.** On Sherman–Gold's 14 bank branches, the CSW max-min variant returned `status=infeasible` for some DMUs.

**Cause.** Side effect of #100 — at the dataset's column magnitudes, the LP dual constraints were tight enough to confuse the solver.

**Fix.** Resolved by the same rescaling fix; all 14 branches now solve cleanly and match R *Benchmarking* to $10^{-9}$.

## Reproducing the verification

```bash
git clone https://github.com/lan-umek/pydeax
cd pydeax
pip install -e ".[all,dev]"

# V1 — golden baselines (regression)
python verification/build_baselines.py
pytest tests/test_baselines.py -v

# V2 — invariants
python verification/check_invariants.py

# V3 — cross-solver (scipy HiGHS, no extra deps needed)
python cross_validation/multi_solver_check.py

# V3+ — vs R Benchmarking (requires R + rpy2)
python cross_validation/cross_validate.py

# V4 — paper replication
pytest tests/test_published_values.py -v
```

CI runs V1, V2, V3 (scipy only), and V4 on every push. V3+ is run by maintainers in a separate Docker image with R installed.

## Reporting a discrepancy

If you find an efficiency value you believe is wrong, please open an issue with:

1. The exact dataset (CSV upload or built-in loader name).
2. The model and orientation.
3. The pydeax version (`python -c "import pydeax; print(pydeax.__version__)"`).
4. Where the "correct" value comes from (paper citation, alternative software, or hand calculation).

Issues that lead to a verified bug are added to V4 as a permanent regression test, so the fix can never silently regress.
