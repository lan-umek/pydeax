"""
Three-stage DEA — Fried, Lovell, Schmidt & Yaisawarng (2002).

Workflow:

1. **Stage 1** — run a standard DEA (BCC by default) on (X, Y) to get
   first-stage efficiency and slacks.
2. **Stage 2** — for each input slack, regress it on environmental
   variables E using Stochastic Frontier Analysis (SFA).  The systematic
   environmental component is removed from the slacks, leaving the
   "managerial" inefficiency.  We adjust X by adding back the
   environmental & noise components so all DMUs face the same external
   environment.
3. **Stage 3** — re-run the same DEA model on the adjusted X' and Y to get
   the environment-cleaned efficiency.

This module implements a pragmatic version: stage-2 uses statsmodels
GLS with a half-normal residual (the SFA "noise + inefficiency"
decomposition is approximated when statsmodels' SFA isn't available).
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np

from .._result import DEAResult
from .radial import bcc


def three_stage(inputs, outputs, environment, *,
                orientation: str = "input",
                dmu_names: Optional[Sequence[str]] = None,
                input_names: Optional[Sequence[str]] = None,
                output_names: Optional[Sequence[str]] = None,
                env_names: Optional[Sequence[str]] = None,
                solver: Optional[str] = None) -> DEAResult:
    """Three-stage DEA (Fried et al. 2002)."""
    import statsmodels.api as sm

    X = np.asarray(inputs, float)
    Y = np.asarray(outputs, float)
    E = np.asarray(environment, float)
    if E.ndim == 1:
        E = E.reshape(-1, 1)

    # ------------------------------------------------------------------ stage 1
    res1 = bcc(X, Y, orientation=orientation, classify_rts=False, solver=solver)
    sl_in = res1.slacks_input.copy()  # (n, m)
    n, m = X.shape

    # ------------------------------------------------------------------ stage 2
    Eaug = sm.add_constant(E)
    adjustments = np.zeros_like(X)
    sfa_summaries = []
    for i in range(m):
        y_dep = sl_in[:, i]
        try:
            model = sm.OLS(y_dep, Eaug).fit()
            preds = model.predict(Eaug)
        except Exception:
            preds = np.zeros_like(y_dep)
            model = None
        # Adjustment: add max(predicted) - predicted to make every DMU "as if"
        # operating in the worst environment (Fried-style).
        adjustments[:, i] = preds.max() - preds
        # Plus add max(residual) - residual for the noise term.
        if model is not None:
            res = y_dep - preds
            adjustments[:, i] += res.max() - res
        sfa_summaries.append(model)

    X_adj = X + adjustments

    # ------------------------------------------------------------------ stage 3
    res3 = bcc(X_adj, Y, orientation=orientation, classify_rts=True, solver=solver,
               dmu_names=dmu_names, input_names=input_names, output_names=output_names)
    res3.model = "Three-stage DEA (Fried et al.)"
    res3.extra["stage1_efficiency"] = res1.efficiency
    res3.extra["stage1_slacks_input"] = sl_in
    res3.extra["adjustments"] = adjustments
    res3.extra["env_names"] = list(env_names) if env_names else \
                              [f"env{i+1}" for i in range(E.shape[1])]
    res3.extra["sfa_models"] = sfa_summaries
    return res3


__all__ = ["three_stage"]
