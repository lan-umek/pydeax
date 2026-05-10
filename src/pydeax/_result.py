"""Result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd


@dataclass
class DEAResult:
    """Result of a DEA model.

    Parameters
    ----------
    efficiency : np.ndarray
        Efficiency score for each DMU (length n).
    slacks_input : np.ndarray, optional
        Input slacks (n x m).
    slacks_output : np.ndarray, optional
        Output slacks (n x s).
    lambdas : np.ndarray, optional
        Intensity (lambda) weights, n x n.
    targets_input : np.ndarray, optional
        Projected (target) inputs.
    targets_output : np.ndarray, optional
        Projected (target) outputs.
    rts : list[str], optional
        Returns-to-scale region for each DMU ('CRS', 'IRS', 'DRS').
    model : str
        Name of the model used.
    orientation : str
        ``"input"``, ``"output"``, ``"non-oriented"`` or ``"none"``.
    dmu_names : list[str], optional
        Display names for the DMUs.
    input_names / output_names : list[str], optional
        Display names for variables.
    extra : dict
        Free-form extras (e.g., bootstrap CIs, stage-level scores).
    """

    efficiency: np.ndarray
    slacks_input: Optional[np.ndarray] = None
    slacks_output: Optional[np.ndarray] = None
    lambdas: Optional[np.ndarray] = None
    targets_input: Optional[np.ndarray] = None
    targets_output: Optional[np.ndarray] = None
    rts: Optional[List[str]] = None
    model: str = "DEA"
    orientation: str = "input"
    dmu_names: Optional[List[str]] = None
    input_names: Optional[List[str]] = None
    output_names: Optional[List[str]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    @property
    def n(self) -> int:
        return int(len(self.efficiency))

    def is_efficient(self, tol: float = 1e-6) -> np.ndarray:
        return np.asarray(np.abs(self.efficiency - 1.0) < tol)

    def peers(self, dmu: int, tol: float = 1e-6) -> Dict[str, float]:
        """Return the reference set (peers with positive lambda) for a DMU."""
        if self.lambdas is None:
            raise RuntimeError("Lambdas not stored on this result.")
        names = self.dmu_names or [f"DMU{i}" for i in range(self.n)]
        return {names[j]: float(self.lambdas[dmu, j])
                for j in range(self.n) if self.lambdas[dmu, j] > tol}

    def to_frame(self) -> pd.DataFrame:
        """Compact DataFrame summarising scores."""
        idx = self.dmu_names or [f"DMU{i}" for i in range(self.n)]
        df = pd.DataFrame({"efficiency": self.efficiency}, index=idx)
        if self.rts is not None:
            df["rts"] = self.rts
        if self.slacks_input is not None and self.input_names is not None:
            for k, name in enumerate(self.input_names):
                df[f"slack_in_{name}"] = self.slacks_input[:, k]
        if self.slacks_output is not None and self.output_names is not None:
            for k, name in enumerate(self.output_names):
                df[f"slack_out_{name}"] = self.slacks_output[:, k]
        return df

    def __repr__(self) -> str:
        eff = self.efficiency
        return (f"<DEAResult model={self.model} orientation={self.orientation} "
                f"n={self.n} mean_eff={eff.mean():.4f} "
                f"#efficient={int(self.is_efficient().sum())}>")


@dataclass
class MalmquistResult:
    """Result of a Malmquist productivity index over consecutive periods.

    Each array is shape (n, T-1) where T = number of periods.
    """
    mi: np.ndarray
    ec: np.ndarray   # efficiency change
    tc: np.ndarray   # technical change
    pec: Optional[np.ndarray] = None  # pure efficiency change (under VRS)
    sec: Optional[np.ndarray] = None  # scale efficiency change
    dmu_names: Optional[List[str]] = None
    period_names: Optional[List[str]] = None

    def to_frame(self) -> pd.DataFrame:
        rows = []
        T = self.mi.shape[1]
        names = self.dmu_names or [f"DMU{i}" for i in range(self.mi.shape[0])]
        periods = self.period_names or [f"t{t+1}-t{t+2}" for t in range(T)]
        for i, name in enumerate(names):
            for t in range(T):
                rows.append({
                    "DMU": name, "period": periods[t],
                    "MI": self.mi[i, t],
                    "EC": self.ec[i, t],
                    "TC": self.tc[i, t],
                    "PEC": self.pec[i, t] if self.pec is not None else None,
                    "SEC": self.sec[i, t] if self.sec is not None else None,
                })
        return pd.DataFrame(rows)
