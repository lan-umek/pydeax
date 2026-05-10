"""Dynamic SBM with carry-over variables (Tone & Tsutsui 2010).

Standard DEA / SBM evaluates each period independently. Real production
processes are linked across time by *carry-over* variables: capital
stock, undepreciated equipment, debts, pollution accumulated from
earlier periods, etc.

The Tone-Tsutsui (2010) Dynamic SBM (DSBM) computes a *single*
efficiency score per DMU that accounts for all T periods jointly and
the inter-period carry-over flows. The carry-over c_j^{t,t+1} of DMU j
between periods t and t+1 is a decision variable that links the t-th
LP block to the (t+1)-th: the same value appears as carry-out of t
and carry-in of t+1.

Four carry-over types are commonly distinguished:

* ``"free"`` - neither penalised nor restricted (intermediate good)
* ``"fixed"`` - locked at the DMU's own value (no slack in either direction)
* ``"good"`` (desirable) - more is better, slack into the constraint penalises
* ``"bad"``  (undesirable) - less is better, slack into the constraint penalises

This simplified implementation supports a *single* one-dimensional
carry-over per DMU. The full Tone-Tsutsui (2014) Dynamic Network SBM
(multiple divisions per period plus intra-period intermediate links) is
a substantial extension left as future work.

References
----------
Tone, K. & Tsutsui, M. (2010). Dynamic DEA: A slacks-based measure
approach. *Omega* 38, 145-156.

Tone, K. & Tsutsui, M. (2014). Dynamic DEA with network structure: A
slacks-based measure approach. *Omega* 42, 124-131.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any, List
import numpy as np
import pulp

from .._lp import solve_lp
from .._utils import _as_2d


def _to_panel(panel_inputs, panel_outputs):
    Xt = [np.asarray(p, float) for p in panel_inputs]
    Yt = [np.asarray(p, float) for p in panel_outputs]
    T = len(Xt)
    if T < 2:
        raise ValueError("Need at least two periods.")
    n = Xt[0].shape[0]
    if any(x.shape[0] != n for x in Xt) or any(y.shape[0] != n for y in Yt):
        raise ValueError("All periods must contain the same n DMUs.")
    return Xt, Yt, T, n


def dynamic_sbm(panel_inputs, panel_outputs, carry_over, *,
                  carry_type: str = "free",
                  rts: str = "vrs",
                  dmu_names: Optional[Sequence[str]] = None,
                  period_names: Optional[Sequence[str]] = None,
                  solver: Optional[str] = None
                  ) -> Dict[str, Any]:
    """Tone-Tsutsui (2010) Dynamic SBM with one carry-over per gap.

    Parameters
    ----------
    panel_inputs : list of n x m arrays, length T
    panel_outputs : list of n x s arrays, length T
    carry_over : array-like, shape (n, T - 1)
        carry-over value ``c_j^{t,t+1}`` between periods t and t+1
        for each DMU j.
    carry_type : {'free', 'fixed', 'good', 'bad'}
        Treatment of the carry-over slacks.
    rts : {'crs', 'vrs', 'nirs', 'ndrs'}
        Returns-to-scale per period.
    dmu_names, period_names : optional sequences for labelling.
    solver : optional LP solver name.

    Returns
    -------
    dict
        ``efficiency``    n-vector of dynamic SBM scores in (0, 1]
        ``feasible``      n boolean array
        ``slacks_input``  list of T arrays (n x m) - input slacks per period
        ``slacks_output`` list of T arrays (n x s) - output slacks per period
        ``slacks_carry``  list of T-1 arrays (n,) - carry-over slacks
        ``period_eff``    n x T array - simple per-period SBM under the
                          dynamic-projected production point
    """
    if carry_type not in ("free", "fixed", "good", "bad"):
        raise ValueError("carry_type must be 'free', 'fixed', 'good' or 'bad'.")
    Xt, Yt, T, n = _to_panel(panel_inputs, panel_outputs)
    m = Xt[0].shape[1]
    s = Yt[0].shape[1]

    C = np.asarray(carry_over, float)
    if C.ndim == 1:
        C = C.reshape(-1, 1)
    if C.shape != (n, T - 1):
        raise ValueError(f"carry_over must have shape (n={n}, T-1={T-1}); "
                          f"got {C.shape}.")

    if dmu_names is None:
        dmu_names = [f"DMU_{j+1}" for j in range(n)]
    if period_names is None:
        period_names = [f"t{t}" for t in range(T)]

    eps = 1e-9
    eff = np.full(n, np.nan)
    feasible = np.zeros(n, dtype=bool)
    slacks_input = [np.zeros((n, m)) for _ in range(T)]
    slacks_output = [np.zeros((n, s)) for _ in range(T)]
    slacks_carry = [np.zeros(n) for _ in range(T - 1)]

    for o in range(n):
        if any((Xt[t][o] <= 0).any() or (Yt[t][o] <= 0).any() for t in range(T)):
            continue  # SBM requires positive data

        prob = pulp.LpProblem(f"DSBM_{o}", pulp.LpMinimize)
        # Charnes-Cooper scalar t (avoid name collision with period 't')
        tt = pulp.LpVariable("tcc", lowBound=eps)
        # lambda_j^p
        Lam = [[pulp.LpVariable(f"L_{p}_{j}", lowBound=0)
                for j in range(n)] for p in range(T)]
        Sm = [[pulp.LpVariable(f"Sm_{p}_{i}", lowBound=0)
               for i in range(m)] for p in range(T)]
        Sp = [[pulp.LpVariable(f"Sp_{p}_{r}", lowBound=0)
               for r in range(s)] for p in range(T)]
        # carry-over slacks for gaps p in [0, T-2]
        if carry_type == "good":
            # missed carry-over (carry-out below own value): slack penalised
            Sc = [pulp.LpVariable(f"Sc_{g}", lowBound=0) for g in range(T - 1)]
        elif carry_type == "bad":
            # excess carry-over: slack penalised
            Sc = [pulp.LpVariable(f"Sc_{g}", lowBound=0) for g in range(T - 1)]
        elif carry_type == "free":
            # signed slack (free, not penalised in objective)
            Sc = [pulp.LpVariable(f"Sc_{g}") for g in range(T - 1)]
        else:  # fixed
            Sc = [pulp.LpVariable(f"Sc_{g}", lowBound=0, upBound=0)
                  for g in range(T - 1)]

        # Objective: numerator of the linearised SBM
        # min  tt - 1/(T*m) sum_p sum_i Sm_p_i / x_o^p_i
        #      + carry-over good penalty (good: extra term on missing carry)
        obj_terms = [tt]
        for p in range(T):
            for i in range(m):
                obj_terms.append(- (1.0 / (T * m)) * Sm[p][i] / Xt[p][o, i])
        if carry_type in ("good", "bad"):
            # Penalise carry-over slack with same scale as outputs/inputs
            # (Tone-Tsutsui 2010 uses 1/(T-1) average)
            for g in range(T - 1):
                # base scale: own carry-over magnitude
                scale = max(abs(C[o, g]), eps)
                obj_terms.append(- (1.0 / ((T - 1) * 1)) * Sc[g] / scale)
        prob += pulp.lpSum(obj_terms)

        # Denominator constraint: tt + 1/(T*s) sum_p sum_r Sp_p_r / y_o^p_r = 1
        denom = [tt]
        for p in range(T):
            for r in range(s):
                denom.append((1.0 / (T * s)) * Sp[p][r] / Yt[p][o, r])
        prob += pulp.lpSum(denom) == 1

        # Per-period production constraints
        for p in range(T):
            for i in range(m):
                prob += (pulp.lpSum(Lam[p][j] * Xt[p][j, i] for j in range(n))
                         + Sm[p][i] == tt * Xt[p][o, i])
            for r in range(s):
                prob += (pulp.lpSum(Lam[p][j] * Yt[p][j, r] for j in range(n))
                         - Sp[p][r] == tt * Yt[p][o, r])

        # Carry-over linking constraint between p and p+1
        for g in range(T - 1):
            # The carry-out at the end of period g must equal the carry-in
            # at the beginning of period g+1.  For each, its convex combination
            # under the period's own lambdas must equal the DMU's own
            # carry-over (with slack).
            if carry_type == "free":
                # free: signed slack
                prob += (pulp.lpSum(Lam[g][j] * C[j, g] for j in range(n))
                         + Sc[g] == tt * C[o, g])
                prob += (pulp.lpSum(Lam[g + 1][j] * C[j, g] for j in range(n))
                         == tt * C[o, g])
            elif carry_type == "fixed":
                # fixed: exact equality both sides
                prob += (pulp.lpSum(Lam[g][j] * C[j, g] for j in range(n))
                         == tt * C[o, g])
                prob += (pulp.lpSum(Lam[g + 1][j] * C[j, g] for j in range(n))
                         == tt * C[o, g])
            elif carry_type == "good":
                # good (desirable): peer's carry-out >= own; slack measures shortfall
                prob += (pulp.lpSum(Lam[g][j] * C[j, g] for j in range(n))
                         - Sc[g] == tt * C[o, g])
                prob += (pulp.lpSum(Lam[g + 1][j] * C[j, g] for j in range(n))
                         == tt * C[o, g])
            elif carry_type == "bad":
                # bad (undesirable): peer's carry-out <= own; slack measures excess
                prob += (pulp.lpSum(Lam[g][j] * C[j, g] for j in range(n))
                         + Sc[g] == tt * C[o, g])
                prob += (pulp.lpSum(Lam[g + 1][j] * C[j, g] for j in range(n))
                         == tt * C[o, g])

        # RTS constraint per period
        for p in range(T):
            if rts == "vrs":
                prob += pulp.lpSum(Lam[p]) == tt
            elif rts == "nirs":
                prob += pulp.lpSum(Lam[p]) <= tt
            elif rts == "ndrs":
                prob += pulp.lpSum(Lam[p]) >= tt
            elif rts != "crs":
                raise ValueError(f"Unknown RTS '{rts}'.")

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            continue

        feasible[o] = True
        eff[o] = float(pulp.value(prob.objective) or 0.0)
        t_val = pulp.value(tt) or eps
        for p in range(T):
            for i in range(m):
                slacks_input[p][o, i] = (pulp.value(Sm[p][i]) or 0.0) / t_val
            for r in range(s):
                slacks_output[p][o, r] = (pulp.value(Sp[p][r]) or 0.0) / t_val
        for g in range(T - 1):
            slacks_carry[g][o] = (pulp.value(Sc[g]) or 0.0) / t_val

    # Per-period efficiency from the projected slacks (for diagnostics)
    period_eff = np.full((n, T), np.nan)
    for p in range(T):
        for o in range(n):
            if not feasible[o]:
                continue
            num_red = 1.0 - (1.0 / m) * np.sum(slacks_input[p][o] / Xt[p][o])
            den_inc = 1.0 + (1.0 / s) * np.sum(slacks_output[p][o] / Yt[p][o])
            period_eff[o, p] = num_red / den_inc

    return {
        "efficiency":      eff,
        "feasible":        feasible,
        "slacks_input":    slacks_input,
        "slacks_output":   slacks_output,
        "slacks_carry":    slacks_carry,
        "period_eff":      period_eff,
        "carry_type":      carry_type,
        "rts":             rts,
        "dmu_names":       list(dmu_names),
        "period_names":    list(period_names),
    }


__all__ = ["dynamic_sbm"]
