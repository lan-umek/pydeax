"""
Explainable DEA (XAI for DEA).

State-of-the-art DEA tells you *that* DMU x is 0.85 efficient, but not *why*.
This module attributes the inefficiency to individual inputs/outputs and to
peer DMUs, and finds counterfactual targets.

* :func:`shap_efficiency` -- exact (small problems) or sampled Shapley
  values that fairly distribute the inefficiency 1 - theta among
  inputs and outputs.
* :func:`counterfactual_target` -- minimum L1-norm change in inputs and/or
  outputs that brings a DMU to the frontier (an LP).
* :func:`peer_influence` -- decomposes the efficient projection into the
  contribution of each peer (rooted in the lambda weights).

References
----------
* Aydin, N., Yurdakul, G. (2023). Assessing countries' performances against
  COVID-19 via WSIDEA and machine learning algorithms. Applied Soft
  Computing.
* Du, K., Worthington, A. C., Zelenyuk, V. (2018). Data envelopment analysis,
  truncated regression and double-bootstrap for panel data with nonparametric
  modelling of nonparametric inefficiency.
"""
from .shap_dea import shap_efficiency
from .counterfactual import counterfactual_target
from .peer import peer_influence

__all__ = ["shap_efficiency", "counterfactual_target", "peer_influence"]
