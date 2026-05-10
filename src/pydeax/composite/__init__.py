"""
Composite indicators via DEA (Benefit-of-the-Doubt).

The Benefit-of-the-Doubt (BoD) approach (Cherchye et al. 2007) builds a
composite index from a set of sub-indicators by giving each unit
"the benefit of the doubt" -- it picks weights that maximise its own
score subject to all units' scores being <= 1.  Equivalent to an
output-oriented CCR with a dummy unit input.

* :func:`bod_composite` -- standard BoD scores
* :func:`bod_composite_with_restrictions` -- BoD with weight bounds
"""
from .bod import bod_composite, bod_composite_with_restrictions
__all__ = ["bod_composite", "bod_composite_with_restrictions"]
