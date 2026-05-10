"""Wrapper around the pyDEA package (https://pypi.org/project/pyDEA/).

Adds pyDEA as a *third* independent reference solver for cross-validation:

  * pydeax              -- the package being verified (PuLP + CBC)
  * scipy.optimize      -- our own from-scratch implementation
  * R Benchmarking      -- de facto academic reference
  * **pyDEA**           -- another independent Python package, different
                            authors, different code organisation

If three or four independent implementations agree, the math is
exceedingly likely to be correct.

pyDEA imports tkinter at module-load time even when used headlessly,
so we install a lightweight stub *before* importing it.
"""
from __future__ import annotations
import sys
import types
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Stub tkinter so pyDEA imports cleanly in headless / CI environments
# ---------------------------------------------------------------------------
def _install_tkinter_stub() -> None:
    if "tkinter" in sys.modules and hasattr(sys.modules["tkinter"], "Tk"):
        return  # real tkinter present
    fake = types.ModuleType("tkinter")

    class _Stub:
        def __init__(self, *a, **kw): pass
        def __getattr__(self, n): return _Stub()
        def __call__(self, *a, **kw): return _Stub()

    for n in ("StringVar", "IntVar", "DoubleVar", "BooleanVar",
                "Tk", "Frame", "Label", "Button", "Entry", "Toplevel",
                "Listbox", "Canvas", "Text", "Menu"):
        setattr(fake, n, _Stub)
    for n in ("ALL", "END", "NORMAL", "DISABLED", "LEFT", "RIGHT",
                "TOP", "BOTTOM", "BOTH", "X", "Y", "W", "E", "N", "S",
                "NW", "NE", "SW", "SE", "CENTER", "HORIZONTAL", "VERTICAL"):
        setattr(fake, n, n.lower())
    sys.modules["tkinter"] = fake
    sys.modules["tkinter.ttk"] = fake
    sys.modules["tkinter.filedialog"] = fake
    sys.modules["tkinter.messagebox"] = fake
    sys.modules["tkinter.font"] = fake


_install_tkinter_stub()


# ---------------------------------------------------------------------------
# Now safe to import pyDEA
# ---------------------------------------------------------------------------
try:
    from pyDEA.core.data_processing.input_data import InputData
    from pyDEA.core.models.envelopment_model_base import EnvelopmentModelBase
    from pyDEA.core.models.envelopment_model import (
        EnvelopmentModelInputOriented, EnvelopmentModelOutputOriented)
    from pyDEA.core.models.envelopment_model_decorators import (
        EnvelopmentModelVRSDecorator, DefaultConstraintCreator)
    from pyDEA.core.models.bound_generators import (
        generate_upper_bound_for_efficiency_score,
        generate_lower_bound_for_efficiency_score)
    PYDEA_AVAILABLE = True
except ImportError as e:
    PYDEA_AVAILABLE = False
    _PYDEA_IMPORT_ERROR = str(e)


# ---------------------------------------------------------------------------
# Build pyDEA's InputData object from numpy arrays
# ---------------------------------------------------------------------------
def _build_input_data(X: np.ndarray, Y: np.ndarray,
                        dmu_names: List[str]) -> "InputData":
    data = InputData()
    n, m = X.shape
    s = Y.shape[1]
    in_cats  = [f"x{i}" for i in range(m)]
    out_cats = [f"y{r}" for r in range(s)]
    # 1) Populate coefficients first so the categories register internally
    for j, dname in enumerate(dmu_names):
        for i, cat in enumerate(in_cats):
            data.add_coefficient(dname, cat, float(X[j, i]))
        for r, cat in enumerate(out_cats):
            data.add_coefficient(dname, cat, float(Y[j, r]))
    # 2) Now declare which are inputs vs outputs
    for cat in in_cats:
        data.add_input_category(cat)
    for cat in out_cats:
        data.add_output_category(cat)
    return data


# ---------------------------------------------------------------------------
# Public API: solve a model and return efficiency vector
# ---------------------------------------------------------------------------
def solve(X: np.ndarray, Y: np.ndarray, *,
            orientation: str = "input",
            rts: str = "crs",
            dmu_names: List[str] = None) -> np.ndarray:
    """Solve a CCR / BCC envelopment model with pyDEA, returning the
    efficiency vector aligned with the input row order."""
    if not PYDEA_AVAILABLE:
        raise ImportError(f"pyDEA not available: {_PYDEA_IMPORT_ERROR}")
    if dmu_names is None:
        dmu_names = [f"DMU_{i}" for i in range(len(X))]
    data = _build_input_data(X, Y, dmu_names)

    if orientation == "input":
        concrete = EnvelopmentModelInputOriented(
            generate_upper_bound_for_efficiency_score)
    elif orientation == "output":
        concrete = EnvelopmentModelOutputOriented(
            generate_lower_bound_for_efficiency_score)
    else:
        raise ValueError("orientation must be 'input' or 'output'")

    model = EnvelopmentModelBase(data, concrete, DefaultConstraintCreator())
    if rts == "vrs":
        model = EnvelopmentModelVRSDecorator(model)
    elif rts != "crs":
        raise ValueError("rts must be 'crs' or 'vrs'")

    sol = model.run()
    # sol.efficiency_scores is a dict keyed by DMU code; map back to row order.
    eff_dict = sol.efficiency_scores
    name2code = {data.DMU_code_to_user_name[c]: c
                   for c in data.DMU_codes}
    return np.array([float(eff_dict[name2code[d]]) for d in dmu_names])


# ---------------------------------------------------------------------------
# Driver: write reference CSVs in the same format as independent_solver.py
# so cross_validate.py can pick either source.
# ---------------------------------------------------------------------------
def main() -> int:
    here = Path(__file__).resolve().parent
    repo = here.parent
    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, str(repo / "verification"))

    from dataset_manifest import MANIFEST                # noqa: E402
    from pydeax import datasets as _ds                   # noqa: E402

    out_dir = here / "pydea_reference"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        ("ccr_input",  "input",  "crs"),
        ("ccr_output", "output", "crs"),
        ("bcc_input",  "input",  "vrs"),
        ("bcc_output", "output", "vrs"),
    ]
    datasets = [d for d in sorted(MANIFEST) if not MANIFEST[d].get("time")
                  and not MANIFEST[d].get("intermediates")]

    print("=== pyDEA reference solver ===")
    print(f"Output dir: {out_dir}\n")
    n = 0
    for ds in datasets:
        print(f"--- {ds} ---")
        spec = MANIFEST[ds]
        df = getattr(_ds, f"load_{ds}")()
        if hasattr(df, "reset_index") and df.index.name == "DMU":
            df = df.reset_index()
        X = df[list(spec["inputs"])].to_numpy(float)
        Y = df[list(spec["outputs"])].to_numpy(float)
        names = df["DMU"].astype(str).tolist()
        for tag, orient, rts in runs:
            label = f"{ds}_{tag}"
            try:
                eff = solve(X, Y, orientation=orient, rts=rts,
                              dmu_names=names)
            except Exception as e:
                print(f"  ERR  {label}: {type(e).__name__}: {e}")
                continue
            pd.DataFrame({"DMU": names,
                            "efficiency": eff}).to_csv(
                out_dir / f"{label}_PYDEA.csv", index=False)
            print(f"  {label:40s} n={len(eff):2d}  mean={float(np.mean(eff)):.4f}")
            n += 1