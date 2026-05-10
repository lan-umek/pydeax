"""
Causal inference for DEA efficiency.

Linking DEA scores with causal estimands:

* :func:`did_efficiency` -- difference-in-differences on efficiency for a
  panel of DMUs with a treated subgroup and a pre/post period.  Returns
  the average treatment effect on the treated (ATT) on efficiency.
* :func:`psm_match` -- propensity score matching of treated vs. control
  DMUs prior to comparing their efficiency distributions.
"""
from .did import did_efficiency
from .psm import psm_match
from .ipw_dr import ipw_efficiency, doubly_robust_efficiency

__all__ = ["did_efficiency", "psm_match",
           "ipw_efficiency", "doubly_robust_efficiency"]
