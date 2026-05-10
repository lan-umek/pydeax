"""Reproducibility hashes for DEA analyses."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd


def _array_signature(arr) -> str:
    a = np.asarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def compute_hash(*, inputs=None, outputs=None,
                 model: str = "", parameters: Optional[Dict[str, Any]] = None,
                 dataset_name: Optional[str] = None) -> str:
    """Compute a canonical SHA-256 hash of an analysis.

    Two analyses with identical (data + model + parameters) produce the same
    hash, allowing exact reproducibility checking.
    """
    payload = {
        "dataset": dataset_name or "",
        "inputs_sig":  _array_signature(inputs)  if inputs  is not None else "",
        "outputs_sig": _array_signature(outputs) if outputs is not None else "",
        "input_shape":  list(np.asarray(inputs).shape)  if inputs  is not None else [],
        "output_shape": list(np.asarray(outputs).shape) if outputs is not None else [],
        "model": model,
        "parameters": parameters or {},
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class ReproRecord:
    """Tracks the configuration of an analysis for reproducibility.

    Use :meth:`to_json` and :meth:`from_json` to serialise.
    """
    dataset_name: str = ""
    model: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    inputs_signature: str = ""
    outputs_signature: str = ""
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    pydeax_version: str = "0.1.0"

    @property
    def hash(self) -> str:
        return compute_hash(
            inputs=None, outputs=None,
            model=self.model,
            parameters={**self.parameters,
                        "_inputs_sig":  self.inputs_signature,
                        "_outputs_sig": self.outputs_signature},
            dataset_name=self.dataset_name,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self); d["hash"] = self.hash; return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_inputs(cls, inputs, outputs, *, model: str,
                    parameters: Optional[Dict[str, Any]] = None,
                    dataset_name: str = "") -> "ReproRecord":
        return cls(dataset_name=dataset_name,
                   model=model,
                   parameters=parameters or {},
                   inputs_signature=_array_signature(inputs),
                   outputs_signature=_array_signature(outputs))


__all__ = ["compute_hash", "ReproRecord"]
