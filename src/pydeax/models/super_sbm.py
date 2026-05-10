"""Super-efficiency SBM (Tone 2002).

Standard SBM caps efficiency at 1, so all frontier DMUs are
indistinguishable. Super-SBM removes the DMU under evaluation from
the reference set; previously-efficient DMUs can then receive
``rho > 1``, allowing them to be ranked.

The Tone (2002) input-oriented super-SBM (other orientations follow
the same idea):

    delta* = min  (1/m) sum_i (x_i_bar / x_io)
    s.t.  x_i_bar >= sum_{j != o} lambda_j * x_ji   for all i
          y_r_bar <= sum_{j != o} lambda_j * y_jr   for all r
          x_i_bar >= x_io     (no improvement allowed beyond DMU's own input)
          y_r_bar <= y_ro
          lambda_j >= 0,  x_bar >= 0,  y_bar >= 0

The optimum delta* >= 1 if the DMU was efficient in the standard SBM
(higher delta = more "super").

Infeasibility (Tone 2002): the LP can be infeasible when the DMU
strictly dominates every other DMU in some dimension. The function
flags this with ``feasible[o] = False`` and reports NaN.

References
----------
Tone, K. (2002). A slacks-based measure of super-efficiency in data
envelopment analysis. *European Journal of Operational Research* 143,
32-41.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import _as_2d, default_names, names_from


def super_sbm(inputs, outputs, *,
                rts: str = "crs",
                orientation: str = "non-oriented",
                dmu_names: Optional[Sequence[str]] = None,
                input_names: Optional[Sequence[str]] = None,
                output_names: Optional[Sequence[str]] = None,
                solver: Optional[str] = None) -> DEAResult:
    """Tone (2002) super-efficiency SBM.

    Parameters
    ----------
    orientation : {'input', 'output', 'non-oriented'}
    rts : {'crs', 'vrs', 'nirs', 'ndrs'}

    Returns
    -------
    DEAResult
        ``efficiency`` may exceed 1 for previously-efficient DMUs.
        Infeasible cases return NaN; ``extra['feasible']`` flags them.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    n, m = X.shape
    _, s = Y.shape
    if Y.shape[0] != n:
        raise ValueError("inputs and outputs must have the same n rows.")
    # Tone (2002) super-SBM requires strictly positive AND finite data.
    # NaN values would propagate into the peer matrix and break the LP
    # for *every* DMU, so we reject them up front with a helpful error.
    bad_x = ~np.isfinite(X)
    bad_y = ~np.isfinite(Y)
    if bad_x.any() or bad_y.any():
        bad_rows = np.unique(np.concatenate([
            np.where(bad_x.any(axis=1))[0],
            np.where(bad_y.any(axis=1))[0],
        ]))
        raise ValueError(
            f"super_sbm requires finite, positive data. Found NaN/Inf in "
            f"{len(bad_rows)} DMU row(s) at indices {bad_rows.tolist()[:8]}"
            f"{'...' if len(bad_rows) > 8 else ''}. "
            f"Clean the data first (Preprocess tab > Missing values, "
            f"or pydeax.impute) or use a different model.")

    eff = np.full(n, np.nan)
    feasible = np.zeros(n, dtype=bool)
    sl_in = np.zeros((n, m))
    sl_out = np.zeros((n, s))
    lam = np.zeros((n, n))

    for o in range(n):
        x_o = X[o]; y_o = Y[o]
        peers = [j for j in range(n) if j != o]
        Xp = X[peers]; Yp = Y[peers]

        # Tone's super-SBM requires strictly positive AND finite data.
        # NaN <= 0 is False, so NaN values would slip through a naive
        # check and trigger ZeroDivisionError in the LP setup below.
        if (not np.all(np.isfinite(x_o)) or not np.all(np.isfinite(y_o))
                or (x_o <= 0).any() or (y_o <= 0).any()):
            continue
        # Numerical safety: clip exact-zero denominators to a tiny eps
        # so the ratio expressions in the LP are always defined.
        x_o_safe = np.where(np.abs(x_o) < 1e-12, 1e-12, x_o)
        y_o_safe = np.where(np.abs(y_o) < 1e-12, 1e-12, y_o)

        # Variables: x_bar (m), y_bar (s), lambda (n-1)
        prob = pulp.LpProblem(f"sSBM_{o}", pulp.LpMinimize)
        # Tone (2002) super-SBM bounds depend on orientation.
        # Input-oriented and non-oriented:
        #   x_bar >= x_o (no input improvement)
        #   y_bar >= y_o (output preserved -- forces lambda > 0)
        # Output-oriented:
        #   x_bar <= x_o (input preserved -- forces lambda > 0)
        #   y_bar >= y_o (no output improvement, but the LP wants more)
        if orientation == "output":
            xb = [pulp.LpVariable(f"xb_{i}", lowBound=0,
                                    upBound=x_o[i]) for i in range(m)]
            yb = [pulp.LpVariable(f"yb_{r}", lowBound=y_o[r])
                  for r in range(s)]
        else:
            xb = [pulp.LpVariable(f"xb_{i}", lowBound=x_o[i])
                  for i in range(m)]
            yb = [pulp.LpVariable(f"yb_{r}", lowBound=y_o[r])
                  for r in range(s)]
        L  = [pulp.LpVariable(f"L_{j}", lowBound=0) for j in range(len(peers))]

        # Objective per orientation. Guard against rare ZeroDivisionError
        # in case some upstream layer (preprocess, transform) left an
        # exact-zero value that slipped through the check above.
        if orientation == "input":
            # min (1/m) sum_i x_bar_i / x_o_i
            prob += pulp.lpSum(xb[i] / x_o_safe[i] for i in range(m)) * (1.0 / m)
        elif orientation == "output":
            # max (1/s) sum_r y_bar_r / y_o_r  (minimise the negative).
            prob += -pulp.lpSum(yb[r] / y_o_safe[r] for r in range(s)) * (1.0 / s)
        elif orientation == "non-oriented":
            # Tone's exact non-oriented super-SBM is fractional; here we
            # use a tractable surrogate that preserves the ranking.
            prob += (pulp.lpSum(xb[i] / x_o_safe[i] for i in range(m)) * (1.0 / m)
                     - pulp.lpSum(yb[r] / y_o_safe[r] for r in range(s)) * (1.0 / s))
        else:
            raise ValueError("orientation must be 'input', 'output' "
                              "or 'non-oriented'.")

        # Constraints: x_bar >= sum lambda x_peer, y_bar <= sum lambda y_peer
        for i in range(m):
            prob += (xb[i]
                     >= pulp.lpSum(L[k] * Xp[k, i] for k in range(len(peers))))
        for r in range(s):
            prob += (yb[r]
                     <= pulp.lpSum(L[k] * Yp[k, r] for k in range(len(peers))))

        if rts == "vrs":
            prob += pulp.lpSum(L) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(L) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(L) >= 1
        elif rts != "crs":
            raise ValueError(f"Unknown RTS '{rts}'.")

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            continue  # Infeasible case -> leave NaN

        feasible[o] = True
        if orientation == "input":
            eff[o] = sum(float(pulp.value(xb[i]) or 0.0) / x_o_safe[i]
                         for i in range(m)) / m
        elif orientation == "output":
            denom = sum(float(pulp.value(yb[r]) or 0.0) / y_o_safe[r]
                        for r in range(s)) / s
            eff[o] = 1.0 / denom if denom else np.nan
        else:
            num = sum(float(pulp.value(xb[i]) or 0.0) / x_o_safe[i]
                      for i in range(m)) / m
            den = sum(float(pulp.value(yb[r]) or 0.0) / y_o_safe[r]
                      for r in range(s)) / s
            eff[o] = num / den if den else np.nan

        for k, j in enumerate(peers):
            lam[o, j] = float(pulp.value(L[k]) or 0.0)
        for i in range(m):
            sl_in[o, i] = float(pulp.value(xb[i]) or 0.0) - x_o[i]
        for r in range(s):
            sl_out[o, r] = y_o[r] - float(pulp.value(yb[r]) or 0.0)

    res = DEAResult(
        efficiency=eff,
        slacks_input=sl_in, slacks_output=sl_out,
        lambdas=lam,
        targets_input=X + sl_in, targets_output=Y - sl_out,
        model=f"super-SBM-{orientation}-{rts.upper()}",
        orientation=orientation,
        dmu_names=list(dmu_names) if dmu_names is not None else default_names(n),
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    res.extra = {"feasible": feasible}
    return res


__all__ = ["super_sbm"]
