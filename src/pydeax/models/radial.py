"""
Radial (envelopment-form) DEA models.

Implements:

* :func:`ccr` — CRS Charnes–Cooper–Rhodes (1978).
* :func:`bcc` — VRS Banker–Charnes–Cooper (1984).
* :func:`nirs` — Non-increasing returns to scale (sum of lambdas <= 1).
* :func:`ndrs` — Non-decreasing returns to scale (sum of lambdas >= 1).

All four use the *envelopment* (primal) formulation with explicit slacks,
solved as a single LP per DMU (slack maximisation enters as a Big-M term in
the objective so we get the radial score and slacks in one pass).

Returned :class:`~pydeax._result.DEAResult` contains efficiency scores,
slacks, intensity weights (lambdas), targets, and (for BCC) RTS classification.
"""

from __future__ import annotations

from typing import Optional, Sequence
import numpy as np
import pulp

from .._lp import solve_lp
from .._result import DEAResult
from .._utils import validate_io, default_names, names_from


_RTS = {
    "crs":  ("==", 1.0, None),   # placeholder — CRS doesn't impose this constraint
    "vrs":  ("==", 1.0, None),
    "nirs": ("<=", 1.0, None),
    "ndrs": (">=", 1.0, None),
}


def _radial_solve(
    X: np.ndarray,
    Y: np.ndarray,
    rts: str = "crs",
    orientation: str = "input",
    eps: float = 1e-6,
    solver: Optional[str] = None,
) -> dict:
    """Run the radial DEA model on every DMU and return raw arrays.

    The LP is solved in *column-rescaled* space (each X/Y column divided
    by its mean) for numerical stability. Radial DEA efficiency is
    units-invariant in theory; in practice CBC's *absolute* tolerance
    can produce drift of ~1e-3 on datasets whose columns span several
    orders of magnitude (e.g. land in hectares vs labour in hours).
    Solving in the rescaled space lets the solver hit its tolerance in
    *relative* terms; the post-LP back-transform recovers slacks in the
    original units.
    """
    n, m = X.shape
    _, s = Y.shape

    # Column means used for rescaling; guard against all-zero columns.
    x_mean = X.mean(axis=0)
    y_mean = Y.mean(axis=0)
    x_mean = np.where(np.abs(x_mean) < 1e-12, 1.0, x_mean)
    y_mean = np.where(np.abs(y_mean) < 1e-12, 1.0, y_mean)
    Xs = X / x_mean
    Ys = Y / y_mean

    eff = np.zeros(n)
    sl_in = np.zeros((n, m))
    sl_out = np.zeros((n, s))
    lam = np.zeros((n, n))

    for o in range(n):
        prob = pulp.LpProblem(f"DEA_{rts}_{orientation}_{o}", pulp.LpMinimize
                              if orientation == "input" else pulp.LpMaximize)

        # decision variables (slacks live in the *rescaled* unit system)
        theta = pulp.LpVariable("theta", lowBound=None)
        lambdas = [pulp.LpVariable(f"lam_{j}", lowBound=0) for j in range(n)]
        s_minus = [pulp.LpVariable(f"sm_{i}", lowBound=0) for i in range(m)]
        s_plus  = [pulp.LpVariable(f"sp_{r}", lowBound=0) for r in range(s)]

        if orientation == "input":
            prob += theta - eps * (pulp.lpSum(s_minus) + pulp.lpSum(s_plus))
            for i in range(m):
                prob += (pulp.lpSum(lambdas[j] * Xs[j, i] for j in range(n))
                         + s_minus[i] == theta * Xs[o, i])
            for r in range(s):
                prob += (pulp.lpSum(lambdas[j] * Ys[j, r] for j in range(n))
                         - s_plus[r] == Ys[o, r])
        elif orientation == "output":
            prob += theta + eps * (pulp.lpSum(s_minus) + pulp.lpSum(s_plus))
            for i in range(m):
                prob += (pulp.lpSum(lambdas[j] * Xs[j, i] for j in range(n))
                         + s_minus[i] == Xs[o, i])
            for r in range(s):
                prob += (pulp.lpSum(lambdas[j] * Ys[j, r] for j in range(n))
                         - s_plus[r] == theta * Ys[o, r])
        else:
            raise ValueError("orientation must be 'input' or 'output'")

        # convexity / RTS constraint
        if rts == "vrs":
            prob += pulp.lpSum(lambdas) == 1
        elif rts == "nirs":
            prob += pulp.lpSum(lambdas) <= 1
        elif rts == "ndrs":
            prob += pulp.lpSum(lambdas) >= 1
        elif rts != "crs":
            raise ValueError(f"Unknown RTS: {rts}")

        status = solve_lp(prob, solver=solver)
        if pulp.LpStatus[status] != "Optimal":
            # numerical fall-back
            eff[o] = np.nan
            continue

        # theta is units-invariant -- read it back as-is
        eff[o] = pulp.value(theta)
        # lambdas are unit-free DMU intensities -- read as-is
        for j in range(n):
            lam[o, j] = max(pulp.value(lambdas[j]) or 0.0, 0.0)
        # slacks were solved in rescaled space; back-transform to original
        # units so downstream code (targets, reports) sees physical magnitudes
        for i in range(m):
            sl_in[o, i] = max(pulp.value(s_minus[i]) or 0.0, 0.0) * x_mean[i]
        for r in range(s):
            sl_out[o, r] = max(pulp.value(s_plus[r]) or 0.0, 0.0) * y_mean[r]

    return {"efficiency": eff, "slacks_input": sl_in, "slacks_output": sl_out,
            "lambdas": lam}


def _projection(X, Y, eff, sl_in, sl_out, orientation):
    if orientation == "input":
        Xt = (eff[:, None] * X) - sl_in
        Yt = Y + sl_out
    else:
        Xt = X - sl_in
        Yt = (eff[:, None] * Y) + sl_out
    return Xt, Yt


def _build_result(X, Y, raw, rts, orientation, dmu_names, input_names, output_names) -> DEAResult:
    eff = raw["efficiency"]
    Xt, Yt = _projection(X, Y, eff, raw["slacks_input"], raw["slacks_output"], orientation)
    return DEAResult(
        efficiency=eff,
        slacks_input=raw["slacks_input"],
        slacks_output=raw["slacks_output"],
        lambdas=raw["lambdas"],
        targets_input=Xt,
        targets_output=Yt,
        model={"crs": "CCR", "vrs": "BCC", "nirs": "NIRS", "ndrs": "NDRS"}[rts],
        orientation=orientation,
        dmu_names=dmu_names,
        input_names=input_names,
        output_names=output_names,
    )


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def ccr(inputs, outputs, *, orientation: str = "input",
        dmu_names: Optional[Sequence[str]] = None,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        solver: Optional[str] = None) -> DEAResult:
    """CCR (CRS) DEA model — Charnes, Cooper & Rhodes (1978)."""
    X, Y = validate_io(inputs, outputs)
    raw = _radial_solve(X, Y, rts="crs", orientation=orientation, solver=solver)
    dmu_names = list(dmu_names) if dmu_names is not None else default_names(X.shape[0])
    input_names = names_from(X, "x", input_names)
    output_names = names_from(Y, "y", output_names)
    return _build_result(X, Y, raw, "crs", orientation, dmu_names, input_names, output_names)


def bcc(inputs, outputs, *, orientation: str = "input", classify_rts: bool = True,
        dmu_names: Optional[Sequence[str]] = None,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        solver: Optional[str] = None) -> DEAResult:
    """BCC (VRS) DEA model — Banker, Charnes & Cooper (1984).

    If ``classify_rts=True`` we additionally solve the CCR & NIRS models so
    that we can classify each DMU into CRS / IRS / DRS regions.
    """
    X, Y = validate_io(inputs, outputs)
    raw = _radial_solve(X, Y, rts="vrs", orientation=orientation, solver=solver)
    dmu_names = list(dmu_names) if dmu_names is not None else default_names(X.shape[0])
    input_names = names_from(X, "x", input_names)
    output_names = names_from(Y, "y", output_names)
    res = _build_result(X, Y, raw, "vrs", orientation, dmu_names, input_names, output_names)

    if classify_rts:
        crs_raw = _radial_solve(X, Y, rts="crs", orientation=orientation, solver=solver)
        nirs_raw = _radial_solve(X, Y, rts="nirs", orientation=orientation, solver=solver)
        res.rts = _classify_rts(crs_raw["efficiency"], raw["efficiency"],
                                nirs_raw["efficiency"], orientation)
        res.extra["scale_efficiency"] = crs_raw["efficiency"] / np.where(raw["efficiency"] == 0, np.nan,
                                                                        raw["efficiency"]) \
                                       if orientation == "input" \
                                       else raw["efficiency"] / np.where(crs_raw["efficiency"] == 0, np.nan,
                                                                          crs_raw["efficiency"])
    return res


def nirs(inputs, outputs, *, orientation: str = "input",
         dmu_names: Optional[Sequence[str]] = None,
         input_names: Optional[Sequence[str]] = None,
         output_names: Optional[Sequence[str]] = None,
         solver: Optional[str] = None) -> DEAResult:
    """Non-increasing returns to scale envelope."""
    X, Y = validate_io(inputs, outputs)
    raw = _radial_solve(X, Y, rts="nirs", orientation=orientation, solver=solver)
    dmu_names = list(dmu_names) if dmu_names is not None else default_names(X.shape[0])
    input_names = names_from(X, "x", input_names)
    output_names = names_from(Y, "y", output_names)
    return _build_result(X, Y, raw, "nirs", orientation, dmu_names, input_names, output_names)


def ndrs(inputs, outputs, *, orientation: str = "input",
         dmu_names: Optional[Sequence[str]] = None,
         input_names: Optional[Sequence[str]] = None,
         output_names: Optional[Sequence[str]] = None,
         solver: Optional[str] = None) -> DEAResult:
    """Non-decreasing returns to scale envelope."""
    X, Y = validate_io(inputs, outputs)
    raw = _radial_solve(X, Y, rts="ndrs", orientation=orientation, solver=solver)
    dmu_names = list(dmu_names) if dmu_names is not None else default_names(X.shape[0])
    input_names = names_from(X, "x", input_names)
    output_names = names_from(Y, "y", output_names)
    return _build_result(X, Y, raw, "ndrs", orientation, dmu_names, input_names, output_names)


def _classify_rts(crs_eff, vrs_eff, nirs_eff, orientation):
    """Classify each DMU as CRS / IRS / DRS based on Tone (2003).

    Rule (input-oriented):
      * CRS: theta_CCR == theta_BCC (no scale inefficiency)
      * IRS: theta_CCR == theta_NIRS (NIRS frontier touches CCR here)
      * DRS: theta_CCR == theta_BCC otherwise (DRS region)
    """
    n = len(crs_eff)
    out = []
    tol = 1e-6
    for i in range(n):
        if orientation == "input":
            crs_i, vrs_i, nirs_i = crs_eff[i], vrs_eff[i], nirs_eff[i]
        else:
            # output-orientation: invert sense
            crs_i, vrs_i, nirs_i = crs_eff[i], vrs_eff[i], nirs_eff[i]
        if abs(crs_i - vrs_i) < tol:
            out.append("CRS")
        elif abs(crs_i - nirs_i) < tol:
            out.append("DRS")
        else:
            out.append("IRS")
    return out


def fdh(inputs, outputs, *, orientation: str = "input",
        dmu_names: Optional[Sequence[str]] = None,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        solver: Optional[str] = None) -> DEAResult:
    """Free Disposal Hull (Deprins-Simar-Tulkens 1984): non-convex DEA.

    Computed via explicit enumeration over peers; no LP needed.
    """
    X, Y = validate_io(inputs, outputs)
    n = X.shape[0]
    eff = np.empty(n)
    if orientation == "input":
        for o in range(n):
            dom_y = np.all(Y >= Y[o] - 1e-12, axis=1)
            if not dom_y.any():
                eff[o] = np.nan
                continue
            cand = np.where(dom_y)[0]
            ratios = np.array([
                np.max(X[j] / np.where(X[o] > 0, X[o], np.inf))
                for j in cand
            ])
            eff[o] = float(ratios.min())
    else:
        for o in range(n):
            dom_x = np.all(X <= X[o] + 1e-12, axis=1)
            if not dom_x.any():
                eff[o] = np.nan
                continue
            cand = np.where(dom_x)[0]
            ratios = np.array([
                np.min(Y[j] / np.where(Y[o] > 0, Y[o], np.inf))
                for j in cand
            ])
            eff[o] = float(ratios.max())
    sl_in = np.zeros((n, X.shape[1]))
    sl_out = np.zeros((n, Y.shape[1]))
    lam = np.zeros((n, n))
    raw = {"efficiency": eff, "slacks_input": sl_in,
           "slacks_output": sl_out, "lambdas": lam}
    dmu_names = list(dmu_names) if dmu_names is not None else default_names(n)
    input_names = names_from(X, "x", input_names)
    output_names = names_from(Y, "y", output_names)
    res = _build_result(X, Y, raw, "crs", orientation,
                          dmu_names, input_names, output_names)
    res.model = "FDH"
    return res
