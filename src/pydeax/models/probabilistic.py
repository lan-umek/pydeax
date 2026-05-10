"""Probabilistic / partial frontier models.

Implements three modern approaches that are robust to outliers and that
allow conditioning on environmental (contextual) variables Z:

* :func:`order_m` - Cazals, Florens & Simar (2002). Average free-disposal
  efficiency over B random samples of size m drawn from the comparable peer
  set. As ``m -> infinity`` the score converges to the FDH efficiency, but
  for finite m the frontier is "expected" rather than "extreme", so a
  single outlier doesn't dominate the picture.

* :func:`order_alpha` - Daouia & Simar (2007). Quantile (1-alpha) instead
  of minimum/maximum over peers. ``alpha = 1`` reproduces FDH; smaller
  alpha trims the alpha tail of the empirical distribution and produces
  a robust frontier.

* :func:`conditional_order_m`, :func:`conditional_order_alpha`
  Daraio & Simar (2005, 2007). Combine the partial-frontier idea with
  kernel weighting on Z, so each DMU is evaluated against peers that
  operate in *similar* environments. Used to disentangle managerial
  inefficiency from environmental disadvantage.

References
----------
Cazals, C., Florens, J.-P. & Simar, L. (2002). Nonparametric frontier
estimation: a robust approach. *Journal of Econometrics* 106, 1-25.

Daouia, A. & Simar, L. (2007). Nonparametric efficiency analysis: a
multivariate conditional quantile approach. *Journal of Econometrics*
140, 375-400.

Daraio, C. & Simar, L. (2005). Introducing environmental variables in
nonparametric frontier models: a probabilistic approach. *Journal of
Productivity Analysis* 24, 93-121.

Daraio, C. & Simar, L. (2007). *Advanced Robust and Nonparametric
Methods in Efficiency Analysis*. Springer.
"""
from __future__ import annotations
from typing import Optional, Sequence, Union
import numpy as np
import pandas as pd

from .._result import DEAResult
from .._utils import _as_2d, default_names, names_from


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _silverman_bandwidth(Z: np.ndarray) -> np.ndarray:
    """Silverman's rule of thumb: h_k = (4 / (d+2))^(1/(d+4)) * n^(-1/(d+4)) * sigma_k.

    Returns one bandwidth per column of Z.
    """
    n, d = Z.shape
    sd = Z.std(axis=0, ddof=1)
    sd = np.where(sd == 0, 1.0, sd)
    factor = (4.0 / (d + 2.0)) ** (1.0 / (d + 4.0))
    return factor * sd * (n ** (-1.0 / (d + 4.0)))


def _gaussian_kernel(u: np.ndarray) -> np.ndarray:
    """Standard Gaussian kernel evaluated at u (vector or matrix)."""
    return np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)


def _epanechnikov_kernel(u: np.ndarray) -> np.ndarray:
    out = np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u * u), 0.0)
    return out


_KERNELS = {"gaussian": _gaussian_kernel, "epanechnikov": _epanechnikov_kernel}


def _conditional_weights(Z: np.ndarray, z_o: np.ndarray,
                          h: np.ndarray, kernel: str = "gaussian") -> np.ndarray:
    """Product kernel weights of every row of Z against z_o.

    Returns an array of length len(Z), entries in [0, ~1].
    """
    K = _KERNELS.get(kernel)
    if K is None:
        raise ValueError(f"Unknown kernel {kernel!r}.")
    u = (Z - z_o) / h           # n x d
    Ku = K(u)                   # n x d
    return Ku.prod(axis=1)      # product kernel


# ---------------------------------------------------------------------------
# Order-m  (Cazals, Florens & Simar 2002)
# ---------------------------------------------------------------------------
def order_m(inputs, outputs, *, m: int = 25, B: int = 200,
             orientation: str = "input",
             random_state: int = 0,
             dmu_names: Optional[Sequence[str]] = None,
             input_names: Optional[Sequence[str]] = None,
             output_names: Optional[Sequence[str]] = None) -> DEAResult:
    """Order-m partial-frontier efficiency.

    For each DMU ``o``:

    1. Identify the comparable peer set
       ``P(o) = {j : y_j >= y_o}`` (input-oriented) or
       ``P(o) = {j : x_j <= x_o}`` (output-oriented).
    2. Repeat B times: draw a random sample of size m (with replacement)
       from ``P(o)`` and compute the FDH efficiency against that sample.
    3. Return the mean across the B replications.

    Scores in (0, infty). For input orientation, < 1 means the DMU lies
    above the order-m frontier (better than the *expected* peer); >= 1
    means below.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n = X.shape[0]
    if Y.shape[0] != n:
        raise ValueError("inputs and outputs must have the same n DMUs.")
    if orientation not in ("input", "output"):
        raise ValueError("orientation must be 'input' or 'output'.")

    rng = np.random.default_rng(random_state)
    eff = np.zeros(n)
    n_peers = np.zeros(n, dtype=int)

    for o in range(n):
        if orientation == "input":
            ref = np.where(np.all(Y >= Y[o], axis=1))[0]
        else:
            ref = np.where(np.all(X <= X[o], axis=1))[0]
        n_peers[o] = len(ref)
        if len(ref) == 0:
            eff[o] = 1.0; continue

        scores = np.empty(B)
        for b in range(B):
            sel = rng.choice(ref, size=m, replace=True)
            if orientation == "input":
                # theta_b = min over j in sample { max_i x_ji / x_oi }
                R = X[sel] / X[o]              # m x m_inputs
                R = np.where(np.isfinite(R), R, np.inf)
                scores[b] = R.max(axis=1).min()
            else:
                # phi_b = max over j { min_r y_jr / y_or }
                R = Y[sel] / Y[o]              # m x s_outputs
                R = np.where(np.isfinite(R), R, 0.0)
                scores[b] = R.min(axis=1).max()
        eff[o] = float(scores.mean())

    res = DEAResult(
        efficiency=eff,
        model=f"order-m (m={m}, B={B})",
        orientation=orientation,
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    res.extra = {"n_peers": n_peers, "m": m, "B": B}
    return res


# ---------------------------------------------------------------------------
# Order-alpha (Daouia & Simar 2007)
# ---------------------------------------------------------------------------
def order_alpha(inputs, outputs, *, alpha: float = 0.95,
                  orientation: str = "input",
                  dmu_names: Optional[Sequence[str]] = None,
                  input_names: Optional[Sequence[str]] = None,
                  output_names: Optional[Sequence[str]] = None) -> DEAResult:
    """Order-alpha quantile frontier.

    For input orientation, given the comparable peer set
    ``P(o) = {j : y_j >= y_o}`` and the ratios
    ``R_j = max_i x_ji / x_oi``, the score is the (1 - alpha) quantile
    of {R_j}. ``alpha = 1`` reproduces FDH (use the minimum); smaller
    alpha trims the lower tail and produces a robust frontier.
    """
    if not (0 < alpha <= 1):
        raise ValueError("alpha must be in (0, 1].")
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n = X.shape[0]
    if Y.shape[0] != n:
        raise ValueError("inputs and outputs must have the same n DMUs.")
    if orientation not in ("input", "output"):
        raise ValueError("orientation must be 'input' or 'output'.")

    eff = np.zeros(n)
    n_peers = np.zeros(n, dtype=int)
    q = (1.0 - alpha) if orientation == "input" else alpha

    for o in range(n):
        if orientation == "input":
            ref = np.where(np.all(Y >= Y[o], axis=1))[0]
        else:
            ref = np.where(np.all(X <= X[o], axis=1))[0]
        n_peers[o] = len(ref)
        if len(ref) == 0:
            eff[o] = 1.0; continue

        if orientation == "input":
            R = X[ref] / X[o]
            R = np.where(np.isfinite(R), R, np.inf)
            agg = R.max(axis=1)
            eff[o] = float(np.quantile(agg, q))
        else:
            R = Y[ref] / Y[o]
            R = np.where(np.isfinite(R), R, 0.0)
            agg = R.min(axis=1)
            eff[o] = float(np.quantile(agg, q))

    res = DEAResult(
        efficiency=eff,
        model=f"order-alpha (alpha={alpha})",
        orientation=orientation,
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    res.extra = {"n_peers": n_peers, "alpha": alpha}
    return res


# ---------------------------------------------------------------------------
# Conditional variants (Daraio & Simar 2005, 2007)
# ---------------------------------------------------------------------------
def conditional_order_m(inputs, outputs, conditions, *,
                          m: int = 25, B: int = 200,
                          h: Optional[Union[float, Sequence[float]]] = None,
                          kernel: str = "gaussian",
                          orientation: str = "input",
                          random_state: int = 0,
                          dmu_names: Optional[Sequence[str]] = None,
                          input_names: Optional[Sequence[str]] = None,
                          output_names: Optional[Sequence[str]] = None
                          ) -> DEAResult:
    """Conditional order-m: peers are *kernel-weighted* by similarity in Z.

    Each draw still requires the dominance condition on outputs (resp.
    inputs); among the eligible peers we sample with probability
    proportional to ``K_h(z_j - z_o)`` (product kernel).

    Parameters
    ----------
    conditions : array-like
        Environmental / contextual variables Z (n x d). May be a single
        column.
    h : float or sequence, optional
        Bandwidth(s). If None, Silverman's rule per dimension.
    kernel : {'gaussian', 'epanechnikov'}
        Kernel for the weights.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    Z = _as_2d(conditions, "conditions")
    n = X.shape[0]
    if Y.shape[0] != n or Z.shape[0] != n:
        raise ValueError("inputs/outputs/conditions must share the same n.")
    if orientation not in ("input", "output"):
        raise ValueError("orientation must be 'input' or 'output'.")

    h_arr = (np.full(Z.shape[1], float(h)) if isinstance(h, (int, float))
             else (np.asarray(h, float) if h is not None
                   else _silverman_bandwidth(Z)))
    if h_arr.shape != (Z.shape[1],):
        raise ValueError(f"h must have length {Z.shape[1]}.")

    rng = np.random.default_rng(random_state)
    eff = np.zeros(n)
    n_peers = np.zeros(n, dtype=int)
    eff_h = np.zeros(n)

    for o in range(n):
        if orientation == "input":
            ref = np.where(np.all(Y >= Y[o], axis=1))[0]
        else:
            ref = np.where(np.all(X <= X[o], axis=1))[0]
        n_peers[o] = len(ref)
        if len(ref) == 0:
            eff[o] = 1.0; continue

        # Kernel weights of each peer relative to o
        w = _conditional_weights(Z[ref], Z[o], h_arr, kernel=kernel)
        if w.sum() <= 0:
            # No comparable Z-similar peer; fall back to unweighted
            w = np.ones(len(ref))
        p = w / w.sum()

        scores = np.empty(B)
        for b in range(B):
            sel = rng.choice(ref, size=m, replace=True, p=p)
            if orientation == "input":
                R = X[sel] / X[o]
                R = np.where(np.isfinite(R), R, np.inf)
                scores[b] = R.max(axis=1).min()
            else:
                R = Y[sel] / Y[o]
                R = np.where(np.isfinite(R), R, 0.0)
                scores[b] = R.min(axis=1).max()
        eff[o] = float(scores.mean())

    res = DEAResult(
        efficiency=eff,
        model=f"conditional order-m (m={m}, B={B}, kernel={kernel})",
        orientation=orientation,
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    res.extra = {"n_peers": n_peers, "m": m, "B": B,
                 "bandwidth": h_arr, "kernel": kernel}
    return res


def conditional_order_alpha(inputs, outputs, conditions, *,
                              alpha: float = 0.95,
                              h: Optional[Union[float, Sequence[float]]] = None,
                              kernel: str = "gaussian",
                              orientation: str = "input",
                              dmu_names: Optional[Sequence[str]] = None,
                              input_names: Optional[Sequence[str]] = None,
                              output_names: Optional[Sequence[str]] = None
                              ) -> DEAResult:
    """Conditional order-alpha: weighted (1-alpha) quantile of peer ratios."""
    if not (0 < alpha <= 1):
        raise ValueError("alpha must be in (0, 1].")
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    Z = _as_2d(conditions, "conditions")
    n = X.shape[0]
    if Y.shape[0] != n or Z.shape[0] != n:
        raise ValueError("inputs/outputs/conditions must share the same n.")
    if orientation not in ("input", "output"):
        raise ValueError("orientation must be 'input' or 'output'.")

    h_arr = (np.full(Z.shape[1], float(h)) if isinstance(h, (int, float))
             else (np.asarray(h, float) if h is not None
                   else _silverman_bandwidth(Z)))

    eff = np.zeros(n)
    n_peers = np.zeros(n, dtype=int)
    q = (1.0 - alpha) if orientation == "input" else alpha

    for o in range(n):
        if orientation == "input":
            ref = np.where(np.all(Y >= Y[o], axis=1))[0]
        else:
            ref = np.where(np.all(X <= X[o], axis=1))[0]
        n_peers[o] = len(ref)
        if len(ref) == 0:
            eff[o] = 1.0; continue

        w = _conditional_weights(Z[ref], Z[o], h_arr, kernel=kernel)
        if w.sum() <= 0:
            w = np.ones(len(ref))

        if orientation == "input":
            R = X[ref] / X[o]
            R = np.where(np.isfinite(R), R, np.inf)
            agg = R.max(axis=1)
        else:
            R = Y[ref] / Y[o]
            R = np.where(np.isfinite(R), R, 0.0)
            agg = R.min(axis=1)

        # Weighted quantile via sorted CDF
        order = np.argsort(agg)
        agg_s = agg[order]; w_s = w[order]
        cw = np.cumsum(w_s) / w_s.sum()
        # Find smallest index where cw >= q
        idx = int(np.searchsorted(cw, q, side="left"))
        idx = min(idx, len(agg_s) - 1)
        eff[o] = float(agg_s[idx])

    res = DEAResult(
        efficiency=eff,
        model=f"conditional order-alpha (alpha={alpha}, kernel={kernel})",
        orientation=orientation,
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    res.extra = {"n_peers": n_peers, "alpha": alpha,
                 "bandwidth": h_arr, "kernel": kernel}
    return res


__all__ = ["order_m", "order_alpha",
           "conditional_order_m", "conditional_order_alpha"]
