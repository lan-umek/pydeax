"""DEA models that handle negative inputs and/or outputs.

Two models are provided:

* :func:`rdm` - Range Directional Measure (Portela, Thanassoulis & Simpson 2004).
  Maximises the fraction beta of the *available improvement range* used by
  the DMU. beta = 0 -> already on the frontier; larger beta -> further inside.
  Naturally handles negatives because the direction vector uses ranges
  rather than levels.

* :func:`modified_sbm` - Modified SBM (Sharp, Liu & Meng 2007). Replaces the
  divisor x_io / y_ro in the classical SBM by ranges, which removes the
  "must be positive" requirement. Returns a non-radial, units-invariant
  efficiency in (0, 1].

Both models use the VRS (BCC) frontier by default because translation
invariance is naturally tied to the convexity constraint.
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import _as_2d, default_names, names_from


# ---------------------------------------------------------------------------
# Range Directional Measure (Portela, Thanassoulis & Simpson 2004)
# ---------------------------------------------------------------------------
def rdm(inputs, outputs, *, rts: str = "vrs",
        dmu_names: Optional[Sequence[str]] = None,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        solver: Optional[str] = None) -> DEAResult:
    """Range Directional Measure for DEA with possibly negative data.

    For DMU o with input vector x_o and output vector y_o, define ranges

        R_i^- = x_io - min_j x_ij      (input "room to shrink")
        R_r^+ = max_j y_rj - y_ro      (output "room to grow")

    Solve

        beta_o* = max  beta
        s.t.  sum_j lambda_j * x_ij <= x_io - beta * R_i^-     for all i
              sum_j lambda_j * y_rj >= y_ro + beta * R_r^+     for all r
              sum_j lambda_j = 1   (VRS, default; CRS removes this)
              lambda_j >= 0

    Efficiency on the [0, 1] scale is returned as ``1 - beta``: 1 means
    on the frontier; smaller values mean the DMU is further inside.

    References
    ----------
    Portela, M.C.A.S., Thanassoulis, E., Simpson, G. (2004).
    "Negative data in DEA: a directional distance approach applied to bank
    branches." *J. of the Operational Research Society* 55, 1111-1121.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("inputs and outputs must have the same number of DMUs.")
    n, m = X.shape
    _, s = Y.shape

    # Ranges
    Rm = X - X.min(axis=0)       # n x m -> per-DMU input range (>= 0)
    Rp = Y.max(axis=0) - Y       # n x s -> per-DMU output range (>= 0)

    eff = np.zeros(n)
    beta_arr = np.zeros(n)
    lam = np.zeros((n, n))
    t_in = np.zeros((n, m))
    t_out = np.zeros((n, s))

    for o in range(n):
        x_o = X[o]; y_o = Y[o]
        rm = Rm[o]; rp = Rp[o]

        prob = pulp.LpProblem(f"RDM_{o}", pulp.LpMaximize)
        beta = pulp.LpVariable("beta", lowBound=0)
        Lam  = [pulp.LpVariable(f"L_{j}", lowBound=0) for j in range(n)]

        prob += beta

        for i in range(m):
            prob += (pulp.lpSum(Lam[j] * X[j, i] for j in range(n))
                     <= x_o[i] - beta * rm[i])
        for r in range(s):
            prob += (pulp.lpSum(Lam[j] * Y[j, r] for j in range(n))
                     >= y_o[r] + beta * rp[r])

        if rts == "vrs":
            prob += pulp.lpSum(Lam) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(Lam) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(Lam) >= 1
        elif rts != "crs":
            raise ValueError(f"Unknown RTS: {rts}")

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            eff[o] = np.nan; beta_arr[o] = np.nan; continue

        b = float(pulp.value(beta) or 0.0)
        beta_arr[o] = b
        eff[o] = max(0.0, 1.0 - b)
        for j in range(n):
            lam[o, j] = float(pulp.value(Lam[j]) or 0.0)
        # Targets: x_target = x_o - beta R-, y_target = y_o + beta R+
        t_in[o]  = x_o - b * rm
        t_out[o] = y_o + b * rp

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    res = DEAResult(
        efficiency=eff,
        slacks_input=X - t_in,
        slacks_output=t_out - Y,
        lambdas=lam,
        targets_input=t_in, targets_output=t_out,
        model=f"RDM-{rts.upper()}", orientation="non-oriented",
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )
    # Stash the raw beta for users who want it
    res.extra = {"beta": beta_arr}
    return res


# ---------------------------------------------------------------------------
# Modified SBM (Sharp, Liu & Meng 2007)
# ---------------------------------------------------------------------------
def modified_sbm(inputs, outputs, *, rts: str = "vrs",
                  orientation: str = "non-oriented",
                  dmu_names: Optional[Sequence[str]] = None,
                  input_names: Optional[Sequence[str]] = None,
                  output_names: Optional[Sequence[str]] = None,
                  solver: Optional[str] = None) -> DEAResult:
    """Modified SBM that handles negative data by using ranges in the
    score's denominator/numerator.

    Definitions per DMU o:

        R_i^- = x_io - min_j x_ij       (>= 0; possibly 0 if DMU has min)
        R_r^+ = max_j y_rj - y_ro       (>= 0; possibly 0 if DMU has max)

    Modified SBM:

        rho_M = min  (1 - (1/m) sum_i s_i^- / R_i^-) /
                     (1 + (1/s) sum_r s_r^+ / R_r^+)
        s.t.  X^T lambda + s^- = x_o
              Y^T lambda - s^+ = y_o
              s^-, s^+, lambda >= 0
              (VRS: sum lambda = 1)

    When R_i^- (or R_r^+) is zero, the corresponding term is dropped.
    The score is in (0, 1]; 1 means efficient.

    Linearised via the Charnes-Cooper transformation (analogous to the
    classical SBM).

    References
    ----------
    Sharp, J.A., Liu, W., Meng, W. (2007). "A modified slacks-based measure
    model for data envelopment analysis with 'natural' negative outputs and
    inputs." *J. of the Operational Research Society* 58, 1672-1677.
    """
    X = _as_2d(inputs, "inputs")
    Y = _as_2d(outputs, "outputs")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("inputs and outputs must have the same number of DMUs.")
    n, m = X.shape
    _, s = Y.shape

    Rm_all = X - X.min(axis=0)
    Rp_all = Y.max(axis=0) - Y

    eff = np.zeros(n)
    sl_in = np.zeros((n, m))
    sl_out = np.zeros((n, s))
    lam = np.zeros((n, n))

    eps = 1e-9

    for o in range(n):
        x_o = X[o]; y_o = Y[o]
        rm = Rm_all[o]; rp = Rp_all[o]
        # Active term sets (skip zero ranges to avoid division-by-zero)
        active_in = [i for i in range(m) if rm[i] > eps]
        active_out = [r for r in range(s) if rp[r] > eps]
        m_eff = max(1, len(active_in))
        s_eff = max(1, len(active_out))

        prob = pulp.LpProblem(f"MSBM_{o}", pulp.LpMinimize)
        t = pulp.LpVariable("t", lowBound=eps)
        Lam = [pulp.LpVariable(f"L_{j}", lowBound=0) for j in range(n)]
        Sm  = [pulp.LpVariable(f"Sm_{i}", lowBound=0) for i in range(m)]
        Sp  = [pulp.LpVariable(f"Sp_{r}", lowBound=0) for r in range(s)]

        if orientation == "non-oriented":
            prob += t - (1.0 / m_eff) * pulp.lpSum(Sm[i] / rm[i] for i in active_in)
            prob += t + (1.0 / s_eff) * pulp.lpSum(Sp[r] / rp[r] for r in active_out) == 1
        elif orientation == "input":
            prob += t - (1.0 / m_eff) * pulp.lpSum(Sm[i] / rm[i] for i in active_in)
            prob += t == 1
        elif orientation == "output":
            prob += t
            prob += t + (1.0 / s_eff) * pulp.lpSum(Sp[r] / rp[r] for r in active_out) == 1
        else:
            raise ValueError("orientation must be 'non-oriented', 'input' or 'output'")

        for i in range(m):
            prob += pulp.lpSum(Lam[j] * X[j, i] for j in range(n)) + Sm[i] == t * x_o[i]
        for r in range(s):
            prob += pulp.lpSum(Lam[j] * Y[j, r] for j in range(n)) - Sp[r] == t * y_o[r]

        if rts == "vrs":
            prob += pulp.lpSum(Lam) == t
        elif rts == "nirs":
            prob += pulp.lpSum(Lam) <= t
        elif rts == "ndrs":
            prob += pulp.lpSum(Lam) >= t
        elif rts != "crs":
            raise ValueError(f"Unknown RTS: {rts}")

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            eff[o] = np.nan
            continue

        t_val = pulp.value(t) or eps
        eff[o] = float(pulp.value(prob.objective))
        for j in range(n):
            lam[o, j] = (pulp.value(Lam[j]) or 0.0) / t_val
        for i in range(m):
            sl_in[o, i] = (pulp.value(Sm[i]) or 0.0) / t_val
        for r in range(s):
            sl_out[o, r] = (pulp.value(Sp[r]) or 0.0) / t_val

    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    return DEAResult(
        efficiency=eff,
        slacks_input=sl_in, slacks_output=sl_out,
        lambdas=lam,
        targets_input=X - sl_in, targets_output=Y + sl_out,
        model=f"Modified-SBM-{orientation}-{rts.upper()}",
        orientation=orientation,
        dmu_names=dmu_names,
        input_names=names_from(X, "x", input_names),
        output_names=names_from(Y, "y", output_names),
    )


__all__ = ["rdm", "modified_sbm"]
