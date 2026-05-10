"""Container that records what each preprocessing step did."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, List
import pandas as pd


@dataclass
class PreprocessReport:
    """A single preprocessing step's effect."""
    method: str
    columns: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)
    n_rows_before: int = 0
    n_rows_after: int = 0
    n_cols_before: int = 0
    n_cols_after: int = 0
    notes: str = ""

    def __repr__(self) -> str:
        return (f"PreprocessReport({self.method!r}, "
                f"cols={self.columns}, "
                f"rows {self.n_rows_before}->{self.n_rows_after})")


class PreprocessPipeline:
    """A simple log of preprocessing steps applied to a dataset."""

    def __init__(self):
        self.steps: List[PreprocessReport] = []

    def add(self, rep: PreprocessReport):
        self.steps.append(rep)

    def __len__(self) -> int:
        return len(self.steps)

    def as_dataframe(self) -> "pd.DataFrame":
        rows = []
        for i, s in enumerate(self.steps, start=1):
            rows.append({
                "step":    i,
                "method":  s.method,
                "columns": ", ".join(s.columns) if s.columns else "(all)",
                "params":  str(s.params) if s.params else "",
                "shape":   f"{s.n_rows_before}x{s.n_cols_before} -> {s.n_rows_after}x{s.n_cols_after}",
                "notes":   s.notes,
            })
        return pd.DataFrame(rows)
