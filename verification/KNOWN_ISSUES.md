# Known issues surfaced by the verification harness

The mathematical-invariant harness (`verification/check_invariants.py`)
runs every theorem in the DEA literature against every bundled dataset.
Most invariants pass on every dataset; the ones below trip on specific
combinations and are tracked here.

## Status overview (snapshot from the most recent V2 run after fixes)

| status | count |
|---|---|
| pass     | 420 / 420 |
| violated | **0** -- all known LP scaling issues fixed |

After the column-rescaling fixes in `src/pydeax/models/csw.py` (#100)
and `src/pydeax/models/radial.py` (#103), every mathematical invariant
in the harness passes on every shipped dataset to LP-solver precision.

### Recently fixed

* **Issue #1 (csw_max_min eff > 1)** -- FIXED in `src/pydeax/models/csw.py`
  by solving the LP in column-rescaled space and back-transforming the
  weights. As a side benefit, csw_max_min now finds a feasible solution
  on `sherman_gold_1985` (previously failed with "no feasible alpha
  found" due to the same scaling problem). A defensive clip +
  `RuntimeWarning` was added in case any residual numerical drift
  appears.

* **Issue #2 (csw_aggregate eff > 1)** -- FIXED by the same change.

* **Issue #3 (CCR scale invariance)** -- FIXED in
  `src/pydeax/models/radial.py` by applying the same column-rescaling
  pattern to all radial models (CCR / BCC / NIRS / NDRS). LP is solved
  in normalised space; theta is units-invariant by construction;
  slacks are back-transformed to original units. After the fix CCR
  efficiency is invariant to input scaling at any factor (k=0.5, k=2,
  k=100), with relative diff = 0.0 to machine precision. The Sherman-
  Gold-1985 4-decimal "discrepancy" between pydeax and HiGHS that V3
  initially flagged disappears as well -- pydeax now also matches
  HiGHS to ~1e-9 on that dataset.

_(Original Issue #3 detail removed -- the CCR scale-invariance failure
is fully fixed; see the "Recently fixed" entry above.)_

---

## Why these were tracked here, not "ignored"

`tests/test_invariants.py` carries a `_KNOWN_FLAKY` set of
(dataset, invariant) pairs marked `xfail`. That means:
* CI does *not* fail on them -- we know they're there.
* If anyone fixes the underlying issue, the xfail flips to "unexpected
  pass" and CI tells us so we can remove it from the known list.
* They remain visible in every test run, so we can't forget about them.

`_KNOWN_FLAKY` is currently **empty**: every invariant passes on
every dataset to LP-solver precision after #100 and #103. The
mechanism is preserved in case future LP solver changes reintroduce
edge cases.
