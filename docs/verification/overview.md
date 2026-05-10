# Verification — overview

Most published DEA software has only basic regression tests. `pydeax` ships with a four-layer verification harness that exercises every model from multiple independent angles. The full report:

| Layer | What it checks | Tests | Status |
|---|---|---|---|
| **V1** Golden baselines | Bit-for-bit regression vs. saved reference values | 557 | ✅ all pass |
| **V2** Mathematical invariants | Theoretical properties (scale invariance, monotonicity, frontier idempotence, …) | 17 theorems × 12 datasets ≈ 420 cases | ✅ 420/420 |
| **V3** Cross-solver consistency | Same input solved by independent LP solvers must agree to ~$10^{-9}$ | 60 (scipy HiGHS, R *Benchmarking*) | ✅ 60/60 |
| **V4** Paper replication | Exact reproduction of published values from foundational papers | 8 cases | ✅ exact rationals (6/7, 12/19, 5/6, 5/7, 1/3) |

**Total: 1,045+ verification checks, all green.**

## V1 — Golden baselines

For every (model × dataset × orientation) triple, a baseline is computed once and pickled. CI re-runs every combination on every commit and asserts equality to within $10^{-9}$.

Run locally:

```bash
python verification/build_baselines.py     # only needed once or after code changes
python verification/check_baselines.py     # pytest-driven regression
```

Files: `verification/dataset_manifest.py` (declarative dataset×role catalog), `verification/model_matrix.py` (model configurations), `verification/baselines/*.pkl` (golden values).

## V2 — Mathematical invariants

Each theorem in `verification/invariants.py` checks a property that must hold mathematically:

- **Scale invariance.** Multiplying inputs by $k$ leaves CCR efficiency unchanged.
- **Translation invariance.** Adding a constant to inputs leaves additive-model slacks unchanged.
- **Monotonicity.** Adding more output (others equal) cannot decrease efficiency.
- **Frontier idempotence.** Re-running DEA on the projected efficient points yields all-1 scores.
- **Returns to scale ordering.** $\theta_{\text{CCR}} \le \theta_{\text{NIRS}} \le \theta_{\text{BCC}}$ on every DMU.
- … 12 more.

Run:

```bash
python verification/check_invariants.py
```

## V3 — Cross-solver consistency

The same LP can be solved by different libraries; if they disagree, at least one is wrong. `pydeax` cross-validates against:

- **scipy HiGHS-IPM and HiGHS-DS** — independent C++ solver inside scipy.
- **R `Benchmarking` package** — the reference implementation in the academic community.

The harness is in `cross_validation/`. Run with:

```bash
python cross_validation/multi_solver_check.py
python cross_validation/cross_validate.py        # vs R (needs rpy2 + R)
```

## V4 — Paper replication

The most stringent test: **exact** reproduction of published efficiency scores for problems where the answer is a rational number computable by hand.

| Source | Test |
|---|---|
| Charnes, Cooper, Rhodes (1978) — Table 1 | DMU 4 efficiency = 6/7 |
| Charnes, Cooper, Rhodes (1978) — Table 1 | DMU 5 efficiency = 12/19 |
| Banker, Charnes, Cooper (1984) — Sect. 4 | DMU 1 BCC = 5/6 |
| Banker, Charnes, Cooper (1984) | DMU 5 BCC = 5/7 |
| Banker, Charnes, Cooper (1984) | DMU 8 BCC = 1/3 |
| Sherman & Gold (1985) | All 14 branches match R *Benchmarking* to $10^{-9}$ |

See `tests/test_published_values.py` for the assertions.

## Why this matters

If you cite a DEA score in a paper, you want certainty that the number is right. The combination of regression baselines, mathematical theorems, independent solvers, and exact published replications provides defence-in-depth: a bug would have to (a) survive 557 regression tests, (b) preserve 17 mathematical properties, (c) match three independent LP solvers, *and* (d) reproduce hand-computed rationals — simultaneously.

Issues that did slip through previous releases (CSW efficiency overflow #100, CCR scale-invariance at extreme magnitudes #103) are documented in [Results](results.md) along with the fix.
