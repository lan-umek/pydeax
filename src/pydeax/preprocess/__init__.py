"""Preprocessing utilities for DEA inputs.

Two families:

* **Negative values** (``translate``, ``shift``, ``absolute``, ``sign_split``,
  ``drop_negative_*``) - prepare data for classical CCR/BCC/SBM, which
  require non-negative values.
* **Variable transformations** (``log``, ``sqrt``, ``standardize``,
  ``normalize``, ``winsorize``, ``apply_expression``) - reshape the
  distributional properties of a column.

Every function returns a *new* DataFrame plus a :class:`PreprocessReport`
describing exactly what was done, so the same pipeline can be re-applied
or attached to an auto-report.
"""

from .negative import (
    negative_summary,
    translate_to_positive,
    shift_by_constant,
    absolute_values,
    sign_split,
    drop_negative_columns,
    drop_negative_rows,
)
from .transform import (
    transform_log,
    transform_sqrt,
    transform_standardize,
    transform_normalize,
    transform_winsorize,
    apply_expression,
)
from .report import PreprocessReport, PreprocessPipeline

__all__ = [
    "negative_summary",
    "translate_to_positive", "shift_by_constant", "absolute_values",
    "sign_split", "drop_negative_columns", "drop_negative_rows",
    "transform_log", "transform_sqrt", "transform_standardize",
    "transform_normalize", "transform_winsorize", "apply_expression",
    "PreprocessReport", "PreprocessPipeline",
]
