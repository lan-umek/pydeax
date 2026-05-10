"""
Scenario / what-if analysis on top of DEA.

* :func:`what_if` -- perturb selected inputs / outputs by a multiplicative
  shock and recompute the efficiency landscape.
* :func:`monte_carlo` -- inject random noise into inputs/outputs and
  report distribution of efficiency for each DMU.
* :func:`compute_hash` -- canonical hash of (data + parameters) for
  reproducibility tracking.
"""
from .whatif import what_if, monte_carlo
from .repro import compute_hash, ReproRecord

__all__ = ["what_if", "monte_carlo", "compute_hash", "ReproRecord"]
