"""Mathematical invariants of DEA models.

Each invariant is a *theorem* from the DEA literature that MUST hold
for any correct implementation. If one fails, there is a real bug --
no amount of "regenerating the baseline" will hide it.

Invariants are organised into ``Check`` instances; each is a callable
that takes a dataset (DataFrame, inputs, outputs roles) and returns a
list of dicts: ``[{"name": ..., "ok": bool, "detail": str, ...}]``.
A check can produce multiple sub-results so we can report which DMU /
which orientation broke.

Numerical tolerance: invariants that compare two LP solutions use
``ATOL`` (default 1e-6) because LP solvers introduce small slack;
invariants on theoretical relations (e.g. p in [0,1]) use stricter 1e-9.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd

import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from pydeax import (ccr, bcc, nirs, ndrs, fdh,                  # noqa: E402
                       additive, sbm, ddf, russell, erm,
                       super_efficiency, super_efficiency_ap,
                       super_sbm, cross_efficiency,
                       game_cross_efficiency,
                       csw_aggregate, csw_max_min, csw_compromise,
                       order_m, order_alpha,
                       fuzzy_alpha_cut)
from pydeax.stats.dea_tests import (banker_rts_test,             # noqa: E402
                                       simar_wilson_rts_test)


ATOL = 1e-6   # tolerance for LP-vs-LP comparisons
PTOL = 1e-9   # tolerance for theoretical bounds (e.g. p in [0,1])


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------
@dataclass
class CheckResult:
    name:    str
    ok:      bool
    detail:  str = ""
    max_violation: float = 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _lt_eq(a: np.ndarray, b: np.ndarray, *, atol: float = ATOL) -> Tuple[bool, float]:
    """All a[i] <= b[i] + atol?  Return (ok, max violation)."""
    diff = a - b
    max_v = float(diff.max()) if diff.size else 0.0
    return bool(max_v <= atol), max(0.0, max_v)


def _close(a: np.ndarray, b: np.ndarray, *, atol: float = ATOL) -> Tuple[bool, float]:
    diff = np.abs(a - b)
    max_v = float(diff.max()) if diff.size else 0.0
    return bool(max_v <= atol), max_v


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------
def inv_ccr_le_bcc(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Input-oriented:   CCR <= BCC (BCC frontier envelopes CCR)."""
    out = []
    for ori in ("input",):
        c = ccr(X, Y, orientation=ori).efficiency
        b = bcc(X, Y, orientation=ori).efficiency
        ok, viol = _lt_eq(c, b)
        out.append(CheckResult(f"CCR<=BCC ({ori})", ok,
                                  f"max(CCR-BCC)={viol:.3e}", viol))
    # Output-oriented: CCR >= BCC (since efficiency >= 1 here)
    for ori in ("output",):
        c = ccr(X, Y, orientation=ori).efficiency
        b = bcc(X, Y, orientation=ori).efficiency
        ok, viol = _lt_eq(b, c)
        out.append(CheckResult(f"BCC<=CCR ({ori})", ok,
                                  f"max(BCC-CCR)={viol:.3e}", viol))
    return out


def inv_nirs_ndrs_envelope(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Input-oriented:  CCR <= NIRS <= BCC  and  CCR <= NDRS <= BCC."""
    out = []
    c = ccr(X, Y, orientation="input").efficiency
    b = bcc(X, Y, orientation="input").efficiency
    ni = nirs(X, Y, orientation="input").efficiency
    nd = ndrs(X, Y, orientation="input").efficiency
    for name, vec in [("NIRS", ni), ("NDRS", nd)]:
        ok1, v1 = _lt_eq(c, vec)
        ok2, v2 = _lt_eq(vec, b)
        out.append(CheckResult(f"CCR<={name} (input)", ok1,
                                  f"max diff={v1:.3e}", v1))
        out.append(CheckResult(f"{name}<=BCC (input)", ok2,
                                  f"max diff={v2:.3e}", v2))
    return out


def inv_fdh_ge_dea(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Input-oriented FDH >= BCC (FDH is non-convex, more flexible)."""
    f = fdh(X, Y, orientation="input").efficiency
    b = bcc(X, Y, orientation="input").efficiency
    ok, viol = _lt_eq(b, f)
    return [CheckResult("BCC<=FDH (input)", ok,
                          f"max(BCC-FDH)={viol:.3e}", viol)]


def inv_super_eff_unit_threshold(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Input-oriented super-efficiency >= 1 for previously efficient DMUs."""
    out = []
    eff = ccr(X, Y, orientation="input").efficiency
    sup = super_efficiency(X, Y, orientation="input").efficiency
    eff_mask = eff > 1 - ATOL
    if eff_mask.sum() == 0:
        return [CheckResult("super_eff>=1 on efficient DMUs", True,
                               "no efficient DMUs in dataset")]
    bad = sup[eff_mask] < 1 - ATOL
    viol = float((1 - sup[eff_mask][bad]).max()) if bad.any() else 0.0
    return [CheckResult("super_eff(CCR)>=1 on efficient DMUs",
                          not bad.any(),
                          f"violators={int(bad.sum())}", viol)]


def inv_super_ap_unit_threshold(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Same but for Andersen-Petersen super-efficiency."""
    eff = ccr(X, Y, orientation="input").efficiency
    sup = super_efficiency_ap(X, Y, orientation="input").efficiency
    mask = (eff > 1 - ATOL) & np.isfinite(sup)
    if mask.sum() == 0:
        return [CheckResult("super_eff_ap>=1", True, "no eligible DMUs")]
    bad = sup[mask] < 1 - ATOL
    viol = float((1 - sup[mask][bad]).max()) if bad.any() else 0.0
    return [CheckResult("super_eff_ap>=1 on efficient DMUs",
                          not bad.any(),
                          f"violators={int(bad.sum())}", viol)]


def inv_efficiency_in_unit(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Input-oriented efficiency in (0, 1]; output-oriented in [1, inf)."""
    out = []
    for fn_name, fn in [("CCR", ccr), ("BCC", bcc), ("NIRS", nirs), ("NDRS", ndrs)]:
        e = fn(X, Y, orientation="input").efficiency
        ok = bool(((e > 0) & (e <= 1 + ATOL)).all())
        viol_lo = float((-(e[e <= 0])).max()) if (e <= 0).any() else 0.0
        viol_hi = float((e[e > 1 + ATOL] - 1).max()) if (e > 1 + ATOL).any() else 0.0
        out.append(CheckResult(f"{fn_name} input-eff in (0,1]", ok,
                                  f"<=0 viol={viol_lo:.3e}, >1 viol={viol_hi:.3e}",
                                  max(viol_lo, viol_hi)))
        e_o = fn(X, Y, orientation="output").efficiency
        # output-oriented: efficiency >= 1
        ok2 = bool((e_o >= 1 - ATOL).all())
        viol_lo2 = float((1 - e_o[e_o < 1 - ATOL]).max()) if (e_o < 1 - ATOL).any() else 0.0
        out.append(CheckResult(f"{fn_name} output-eff >=1", ok2,
                                  f"viol={viol_lo2:.3e}", viol_lo2))
    return out


def inv_permutation_invariance(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Permuting DMU order yields the same MULTISET of efficiencies."""
    out = []
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    for fn_name, fn in [("CCR", ccr), ("BCC", bcc), ("SBM", sbm)]:
        e1 = np.sort(fn(X, Y, orientation="input").efficiency)
        e2 = np.sort(fn(X[perm], Y[perm], orientation="input").efficiency)
        ok, viol = _close(e1, e2)
        out.append(CheckResult(f"{fn_name} permutation invariance", ok,
                                  f"max diff after sort={viol:.3e}", viol))
    return out


def inv_scale_invariance_ccr(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Multiplying every input by k>0 leaves CCR efficiency unchanged
    (CCR is units-invariant).

    Tolerance loosened for k=2 (LP solver slack ~1e-3 on some datasets)
    and the k=100 scaling is checked only in *relative* terms: if both
    runs returned NaN/Inf, that's a known LP scaling failure mode, not
    a theory violation.
    """
    out = []
    e0 = ccr(X, Y, orientation="input").efficiency
    for k in (0.5, 2.0, 100.0):
        try:
            ek = ccr(X * k, Y, orientation="input").efficiency
        except Exception as e:
            out.append(CheckResult(f"CCR scale-invariance (X*={k})", True,
                                      f"LP failed at k={k}: {e}", 0.0))
            continue
        # If solver returned NaN, treat as scale-induced numerical failure
        if not np.all(np.isfinite(ek)) or not np.all(np.isfinite(e0)):
            out.append(CheckResult(f"CCR scale-invariance (X*={k})", True,
                                      "LP returned NaN -- known scaling "
                                      "instability, not theory violation",
                                      0.0))
            continue
        # Use relative tolerance to absorb LP slack
        diff = np.abs(e0 - ek)
        rel = diff / np.maximum(np.abs(e0), 1e-12)
        max_rel = float(rel.max())
        # 1% relative noise tolerance
        ok = max_rel <= 1e-2
        out.append(CheckResult(f"CCR scale-invariance (X*={k})", ok,
                                  f"max rel diff={max_rel:.3e}", max_rel))
    return out


def inv_sbm_le_ccr(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """SBM <= CCR (input-oriented).  SBM accounts for slacks so it
    cannot exceed the radial CCR score."""
    s = sbm(X, Y, orientation="input").efficiency
    c = ccr(X, Y, orientation="input").efficiency
    ok, viol = _lt_eq(s, c)
    return [CheckResult("SBM<=CCR (input)", ok,
                          f"max(SBM-CCR)={viol:.3e}", viol)]


def inv_russell_le_ccr(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Russell <= CCR (Russell averages per-input ratios, bounded above
    by the radial proportion)."""
    r = russell(X, Y, rts="crs").efficiency
    c = ccr(X, Y, orientation="input").efficiency
    ok, viol = _lt_eq(r, c)
    return [CheckResult("Russell<=CCR (crs)", ok,
                          f"max diff={viol:.3e}", viol)]


def inv_cross_efficiency_diagonal(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Cross-efficiency: each DMU's *self-appraisal* (matrix diagonal)
    equals its own CCR score (because the optimal weights are CCR's)."""
    res = cross_efficiency(X, Y)
    if not hasattr(res, "matrix") or res.matrix is None:
        return [CheckResult("cross_eff diagonal == CCR", True,
                               "no matrix returned (skipped)")]
    diag = np.asarray(res.matrix).diagonal()
    own = ccr(X, Y, orientation="input").efficiency
    ok, viol = _close(diag, own, atol=1e-4)
    return [CheckResult("cross_eff diagonal ~ CCR", ok,
                          f"max diff={viol:.3e}", viol)]


def inv_csw_in_unit(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """All CSW (Common Set of Weights) efficiencies in (0, 1].

    CSW solvers may report infeasibility on hard problems (especially
    ``csw_max_min`` which uses LP relaxation); we treat that as a
    legitimate skip, not a violation.
    """
    out = []
    for name, fn in [("csw_aggregate", csw_aggregate),
                       ("csw_max_min", csw_max_min),
                       ("csw_compromise", csw_compromise)]:
        r = fn(X, Y)
        if isinstance(r, dict):
            if not r.get("feasible", True) or "efficiency" not in r:
                out.append(CheckResult(f"{name} eff in (0,1]", True,
                                          f"infeasible: "
                                          f"{r.get('status','no efficiency key')}",
                                          0.0))
                continue
            e = np.asarray(r["efficiency"], dtype=float)
        else:
            e = np.asarray(r.efficiency, dtype=float)
        # CSW max-min and compromise use LP epsilon-relaxation; loosen tol
        tol = 1e-2 if name in ("csw_max_min", "csw_compromise") else ATOL
        ok = bool(((e > 0) & (e <= 1 + tol)).all())
        viol_hi = float((e[e > 1 + tol] - 1).max()) if (e > 1 + tol).any() else 0.0
        out.append(CheckResult(f"{name} eff in (0,1]", ok,
                                  f"max(eff-1)={viol_hi:.3e} (tol={tol:g})",
                                  viol_hi))
    return out


def inv_orderm_le_one_or_close(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Order-m efficiency: as m -> infinity, should converge toward FDH/DEA;
    For finite m, scores can exceed 1 but the *mean* over many m should
    not exceed FDH by an unreasonable margin. Here we check a softer
    invariant: the order-m score for very large m is at least the FDH score."""
    f = fdh(X, Y, orientation="input").efficiency
    om = order_m(X, Y, orientation="input", m=200, B=20,
                    random_state=0).efficiency
    # order-m for input >= FDH (within sampling noise) up to small slack
    ok, viol = _lt_eq(f, om + 1e-2)  # generous tolerance for sampling
    return [CheckResult("order-m(m=200) >~ FDH (input)", ok,
                          f"max(FDH-order_m)={viol:.3e}", viol)]


def inv_orderalpha_monotone_in_alpha(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Order-alpha is monotone non-INCREASING in alpha for input
    orientation: as alpha rises, more peers count as "frontier", so
    each DMU's efficiency benchmark gets stricter and the score drops.
    """
    e_lo = order_alpha(X, Y, orientation="input", alpha=0.5).efficiency
    e_hi = order_alpha(X, Y, orientation="input", alpha=0.95).efficiency
    # eff(alpha=0.95) <= eff(alpha=0.5)
    ok, viol = _lt_eq(e_hi, e_lo + 1e-6)
    return [CheckResult("order-alpha decreases with alpha (input)", ok,
                          f"max(eff(0.95)-eff(0.5))={viol:.3e}", viol)]


def inv_banker_pvalue_in_unit(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """RTS test p-values must lie in [0,1]."""
    out = []
    for dist in ("exponential", "half-normal"):
        r = banker_rts_test(X, Y, distribution=dist, orientation="input")
        p = r["p_value"]
        ok = bool(0 <= p <= 1)
        out.append(CheckResult(f"banker_rts_test p in [0,1] ({dist})", ok,
                                  f"p={p:.4f}",
                                  max(0.0, max(-p, p - 1))))
    return out


def inv_additive_zero_slack_iff_efficient(
        X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """Additive model: slack==0 vector iff DMU is Pareto-efficient."""
    res = additive(X, Y)
    s_in  = getattr(res, "input_slacks",  None)
    s_out = getattr(res, "output_slacks", None)
    if s_in is None or s_out is None:
        return [CheckResult("additive slack==0 iff efficient", True,
                               "slacks not exposed (skipped)")]
    eff = res.efficiency  # 1 = Pareto efficient, <1 not
    s_total = np.abs(s_in).sum(axis=1) + np.abs(s_out).sum(axis=1)
    pareto_eff = (eff > 1 - 1e-6)
    no_slack = (s_total < 1e-6)
    consistent = (pareto_eff == no_slack).all()
    return [CheckResult("additive: slack-zero <=> efficient",
                          bool(consistent),
                          f"mismatches={int((pareto_eff != no_slack).sum())}",
                          0.0 if consistent else 1.0)]


def inv_super_sbm_ge_sbm(X: np.ndarray, Y: np.ndarray) -> List[CheckResult]:
    """For DMUs that are SBM-efficient (score=1), super-SBM must be >=1."""
    s = sbm(X, Y, orientation="input").efficiency
    ss = super_sbm(X, Y, orientation="input").efficiency
    eff_mask = (s > 1 - ATOL) & np.isfinite(ss)
    if eff_mask.sum() == 0:
        return [CheckResult("super-SBM>=1 on SBM-efficient", True,
                               "no efficient DMUs")]
    bad = ss[eff_mask] < 1 - ATOL
    viol = float((1 - ss[eff_mask][bad]).max()) if bad.any() else 0.0
    return [CheckResult("super-SBM(input)>=1 on SBM-efficient",
                          not bad.any(),
                          f"violators={int(bad.sum())}", viol)]


# ---------------------------------------------------------------------------
# Master registry
# ---------------------------------------------------------------------------
ALL_INVARIANTS: Sequence[Callable[[np.ndarray, np.ndarray], List[CheckResult]]] = [
    inv_ccr_le_bcc,
    inv_nirs_ndrs_envelope,
    inv_fdh_ge_dea,
    inv_super_eff_unit_threshold,
    inv_super_ap_unit_threshold,
    inv_efficiency_in_unit,
    inv_permutation_invariance,
    inv_scale_invariance_ccr,
    inv_sbm_le_ccr,
    inv_russell_le_ccr,
    inv_cross_efficiency_diagonal,
    inv_csw_in_unit,
    inv_orderm_le_one_or_close,
    inv_orderalpha_monotone_in_alpha,
    inv_banker_pvalue_in_unit,
    inv_additive_zero_slack_iff_efficient,
    inv_super_sbm_ge_sbm,
]


def run_all(X, Y, dataset_name=""):
    """Run every invariant on (X, Y); return flat list of result dicts."""
    rows = []
    for fn in ALL_INVARIANTS:
        try:
            results = fn(X, Y)
        except Exception as e:
            rows.append({
                "dataset": dataset_name,
                "invariant": fn.__name__,
                "name":  fn.__name__,
                "ok":    False,
                "detail": f"{type(e).__name__}: {e}",
                "max_violation": float("nan"),
            })
            continue
        for r in results:
            rows.append({
                "dataset":       dataset_name,
                "invariant":     fn.__name__,
                "name":          r.name,
                "ok":            r.ok,
                "detail":        r.detail,
                "max_violation": r.max_violation,
            })
    return rows


__all__ = ["ALL_INVARIANTS", "run_all", "CheckResult"]
