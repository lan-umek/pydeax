"""
Simar–Wilson smoothed bootstrap (1998, 2000) for DEA.

Steps:

1. Compute original efficiency scores ``theta_o`` for every DMU using a
   chosen DEA model (CCR by default).
2. For B replications:

   a. Sample ``theta*_o`` from the smoothed empirical distribution of the
      reflected scores (the "reflection" trick keeps the support in
      ``[0, 1]``).
   b. Construct pseudo-data using ``x*_o = (theta_o / theta*_o) x_o``.
   c. Re-estimate efficiency for every DMU using the pseudo-sample as
      the reference frontier.

3. Bias corrected score   ``theta^BC = 2 theta_o - mean(theta*_b)``.
   Confidence interval from the empirical quantiles.
"""

from __future__ import annotations
from typing import Optional, Sequence
import numpy as np

from .._result import DEAResult
from .radial import ccr


def _smooth_sample(theta: np.ndarray, h: float, rng: np.random.Generator) -> np.ndarray:
    """Reflection-method smoothed bootstrap of theta in [0, 1]."""
    n = len(theta)
    # 1. reflect around 1
    refl = np.concatenate([theta, 2 - theta])
    # 2. bootstrap with replacement from the reflected sample
    star = rng.choice(refl, size=n, replace=True)
    # 3. add normal jitter with bandwidth h
    star += h * rng.standard_normal(n)
    # 4. fold back
    star = np.where(star > 1, 2 - star, star)
    star = np.clip(star, 1e-9, 1.0)
    # 5. correction so that variance matches Silverman's rule
    mean = theta.mean()
    var = theta.var(ddof=1)
    star = mean + (1 + h ** 2 / max(var, 1e-12)) ** -0.5 * (star - mean)
    star = np.clip(star, 1e-9, 1.0)
    return star


def simar_wilson_bootstrap(inputs, outputs, *, B: int = 1000, h: Optional[float] = None,
                           ci: float = 0.95, orientation: str = "input",
                           rts: str = "crs", random_state: Optional[int] = None,
                           dmu_names: Optional[Sequence[str]] = None,
                           solver: Optional[str] = None) -> DEAResult:
    """Smoothed bootstrap for DEA scores."""
    X = np.asarray(inputs, float); Y = np.asarray(outputs, float)
    n = X.shape[0]
    rng = np.random.default_rng(random_state)

    # Original DEA
    if rts == "crs":
        res0 = ccr(X, Y, orientation=orientation, solver=solver)
    else:
        from .radial import bcc, nirs, ndrs
        fn = {"vrs": bcc, "nirs": nirs, "ndrs": ndrs}[rts]
        res0 = fn(X, Y, orientation=orientation, solver=solver)
    theta = np.asarray(res0.efficiency, float)

    # Silverman bandwidth on the reflected sample
    if h is None:
        s = theta.std(ddof=1)
        if s == 0:
            h = 0.01
        else:
            h = 0.9 * s * (2 * n) ** (-1 / 5)

    boot = np.zeros((B, n))
    for b in range(B):
        theta_star = _smooth_sample(theta, h, rng)
        if orientation == "input":
            X_star = (theta / theta_star)[:, None] * X
            Y_star = Y
        else:
            X_star = X
            Y_star = (theta_star / theta)[:, None] * Y

        res = ccr(X_star, Y_star, orientation=orientation, solver=solver) if rts == "crs" \
              else {"vrs": __import__("pydeax.models.radial", fromlist=["bcc"]).bcc,
                    "nirs": __import__("pydeax.models.radial", fromlist=["nirs"]).nirs,
                    "ndrs": __import__("pydeax.models.radial", fromlist=["ndrs"]).ndrs
                   }[rts](X_star, Y_star, orientation=orientation, solver=solver)
        boot[b] = res.efficiency

    bias = boot.mean(axis=0) - theta
    bc = theta - bias
    alpha = 1 - ci
    lo = np.quantile(boot, alpha / 2, axis=0)
    hi = np.quantile(boot, 1 - alpha / 2, axis=0)

    res0.extra.update({
        "bootstrap_replicates": boot,
        "bias": bias,
        "bias_corrected": bc,
        "ci_lower": lo,
        "ci_upper": hi,
        "ci": ci,
        "B": B,
        "bandwidth": h,
    })
    res0.model = f"{res0.model} + Simar-Wilson bootstrap (B={B})"
    return res0


__all__ = ["simar_wilson_bootstrap"]
