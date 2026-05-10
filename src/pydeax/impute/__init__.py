"""Missing-value imputation methods tailored for DEA workflows.

Two families:

* **Cross-sectional** (one observation per DMU): mean / median / constant /
  group-mean / KNN / iterative (MICE-style) / regression.
* **Panel** (DMU x time): forward-fill, backward-fill, linear interpolation
  inside each DMU.

All functions return a *new* DataFrame plus an :class:`ImputationReport`
recording which cells changed and what method was used. The report can be
attached to auto-generated reports for full transparency.
"""

from .core import (
    missing_summary,
    ImputationReport,
    impute_mean,
    impute_median,
    impute_constant,
    impute_group_mean,
    impute_knn,
    impute_iterative,
    impute_regression,
    impute_drop,
)
from .panel import (
    impute_panel_ffill,
    impute_panel_bfill,
    impute_panel_linear,
    impute_panel_mean,
)
from .auto import impute_auto

__all__ = [
    "missing_summary", "ImputationReport",
    "impute_mean", "impute_median", "impute_constant",
    "impute_group_mean", "impute_knn", "impute_iterative",
    "impute_regression", "impute_drop",
    "impute_panel_ffill", "impute_panel_bfill",
    "impute_panel_linear", "impute_panel_mean",
    "impute_auto",
]
