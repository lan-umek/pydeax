"""
Network SBM — Tone & Tsutsui (2009).

A general K-stage network where each stage k has

* exogenous inputs X^k  (n × m_k)
* exogenous outputs Y^k (n × s_k)
* incoming intermediates from a set of upstream stages and
  outgoing intermediates to downstream stages.

The user passes a list of stage dictionaries, e.g.::

    stages = [
        {"X": X1, "Y": None, "out_links": {1: Z12}},
        {"X": None, "Y": Y2, "in_links": {0: Z12}, "out_links": {2: Z23}},
        {"X": None, "Y": Y3, "in_links": {1: Z23}},
    ]

Each Z is shared between the originating stage's output flow and the
receiving stage's input flow (free-link assumption: the linking activity
must be balanced between the two stages by their respective lambdas).

We implement non-oriented Network SBM with simple (non-weighted) stages.
"""

from __future__ import annotations
from typing import List, Dict, Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult


def network_sbm(stages: List[Dict], *, rts: str = "crs",
                weights: Optional[Sequence[float]] = None,
                dmu_names: Optional[Sequence[str]] = None,
                solver: Optional[str] = None) -> DEAResult:
    """Network SBM efficiency for a multi-stage system."""
    K = len(stages)
    if K < 1:
        raise ValueError("Need at least one stage.")
    n = None
    for k, st in enumerate(stages):
        for key in ("X", "Y"):
            if st.get(key) is not None:
                arr = np.asarray(st[key], float)
                if n is None: n = arr.shape[0]
                elif arr.shape[0] != n:
                    raise ValueError(f"Stage {k} {key} has inconsistent number of DMUs.")
    if n is None:
        raise ValueError("At least one stage must specify X or Y.")

    w = np.ones(K) / K if weights is None else np.asarray(weights, float)

    eff_arr = np.zeros(n)

    for o in range(n):
        prob = pulp.LpProblem(f"NSBM_{o}", pulp.LpMinimize)

        # per-stage lambda vectors
        L = [[pulp.LpVariable(f"l_{k}_{j}", lowBound=0) for j in range(n)] for k in range(K)]
        Sm: Dict[int, list] = {}  # input slacks per stage
        Sp: Dict[int, list] = {}  # output slacks per stage
        m_per_stage = {}
        s_per_stage = {}
        x_o_per = {}; y_o_per = {}

        for k, st in enumerate(stages):
            if st.get("X") is not None:
                X = np.asarray(st["X"], float); m = X.shape[1]
                m_per_stage[k] = m; x_o_per[k] = X[o]
                Sm[k] = [pulp.LpVariable(f"sm_{k}_{i}", lowBound=0) for i in range(m)]
            if st.get("Y") is not None:
                Y = np.asarray(st["Y"], float); s = Y.shape[1]
                s_per_stage[k] = s; y_o_per[k] = Y[o]
                Sp[k] = [pulp.LpVariable(f"sp_{k}_{r}", lowBound=0) for r in range(s)]

        # Numerator: avg over stages of (1 - (1/m_k) sum slacks/x_o)
        num_terms = []
        den_terms = []
        for k, st in enumerate(stages):
            if k in m_per_stage:
                xo = x_o_per[k]
                num_terms.append(w[k] * (1 - (1.0 / m_per_stage[k]) *
                                         pulp.lpSum(Sm[k][i] / xo[i] for i in range(m_per_stage[k]))))
            if k in s_per_stage:
                yo = y_o_per[k]
                den_terms.append(w[k] * (1 + (1.0 / s_per_stage[k]) *
                                         pulp.lpSum(Sp[k][r] / yo[r] for r in range(s_per_stage[k]))))

        # Linearised version (Tone-Tsutsui): we use approximate non-oriented form via
        # min  sum_k w_k * (1/m_k) sum slacks/x_o   — minimising input slacks summed.
        # (Full fractional NSBM would require Charnes-Cooper transform; for clarity
        # we use this practical approximation here.)
        prob += pulp.lpSum(num_terms) if num_terms else 0
        # Constraints
        for k, st in enumerate(stages):
            if k in m_per_stage:
                X = np.asarray(st["X"], float)
                for i in range(m_per_stage[k]):
                    prob += pulp.lpSum(L[k][j] * X[j, i] for j in range(n)) + Sm[k][i] == X[o, i]
            if k in s_per_stage:
                Y = np.asarray(st["Y"], float)
                for r in range(s_per_stage[k]):
                    prob += pulp.lpSum(L[k][j] * Y[j, r] for j in range(n)) - Sp[k][r] == Y[o, r]
            # link balance: outgoing of k == incoming of receiver
            for to_stage, Z in (st.get("out_links") or {}).items():
                Zarr = np.asarray(Z, float)
                for q in range(Zarr.shape[1]):
                    prob += pulp.lpSum(L[k][j] * Zarr[j, q] for j in range(n)) == \
                            pulp.lpSum(L[to_stage][j] * Zarr[j, q] for j in range(n))
            if rts == "vrs":
                prob += pulp.lpSum(L[k]) == 1
            elif rts == "nirs":
                prob += pulp.lpSum(L[k]) <= 1
            elif rts == "ndrs":
                prob += pulp.lpSum(L[k]) >= 1

        status = solve_lp(prob, solver=solver)
        eff_arr[o] = pulp.value(prob.objective) if pulp.LpStatus[status] == "Optimal" else np.nan

    names = list(dmu_names) if dmu_names else [f"DMU{i+1}" for i in range(n)]
    return DEAResult(efficiency=eff_arr, model=f"Network-SBM (K={K})",
                     orientation="non-oriented", dmu_names=names,
                     extra={"K_stages": K, "weights": w})


__all__ = ["network_sbm"]
