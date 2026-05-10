"""Time-series forecasting of per-DMU efficiency.

Given a panel of efficiency scores (n DMUs x T periods), forecast each
DMU's efficiency H periods ahead. Uses statsmodels' Exponential
Smoothing (Holt-Winters) which works well on short series and doesn't
need a heavy dependency like Prophet.
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import pandas as pd


def forecast_efficiency_panel(efficiency_panel, *,
                                  horizon: int = 3,
                                  method: str = "exp_smoothing",
                                  ci: float = 0.95,
                                  dmu_names: Optional[Sequence[str]] = None,
                                  period_names: Optional[Sequence[str]] = None
                                  ) -> pd.DataFrame:
    """Forecast efficiency H periods ahead for every DMU in the panel.

    Parameters
    ----------
    efficiency_panel : 2-D array (n DMUs x T periods)
    horizon : int
        Number of future periods to forecast.
    method : {'exp_smoothing', 'linear', 'naive'}
        - ``exp_smoothing``: Holt-Winters with auto-fit (default)
        - ``linear``: simple OLS extrapolation
        - ``naive``: last observation carried forward
    ci : float
        Confidence-interval coverage in (0, 1).
    dmu_names, period_names : optional labels.

    Returns
    -------
    pandas.DataFrame
        Long-format with columns: DMU, period, efficiency,
        ci_lower, ci_upper, kind ('history' or 'forecast').
    """
    E = np.asarray(efficiency_panel, float)
    if E.ndim != 2:
        raise ValueError("efficiency_panel must be 2-D (n_dmus x n_periods)")
    n, T = E.shape
    dmus = (list(dmu_names) if dmu_names is not None
             else [f"DMU{i+1}" for i in range(n)])
    if period_names is not None:
        periods = list(period_names)
    else:
        periods = list(range(T))
    # Future period labels - assume integer increment if numeric
    if all(isinstance(p, (int, np.integer)) for p in periods):
        future = [periods[-1] + i + 1 for i in range(horizon)]
    else:
        future = [f"t+{i+1}" for i in range(horizon)]

    rows = []
    for i in range(n):
        series = E[i]
        # History rows
        for t, val in zip(periods, series):
            rows.append({"DMU": dmus[i], "period": t,
                          "efficiency": float(val),
                          "ci_lower": np.nan, "ci_upper": np.nan,
                          "kind": "history"})

        # Forecast
        try:
            mean, lo, hi = _forecast_one(series, horizon, method, ci)
        except Exception:
            mean = np.full(horizon, series[-1])
            lo = mean.copy(); hi = mean.copy()
        for t, m, l, h in zip(future, mean, lo, hi):
            rows.append({"DMU": dmus[i], "period": t,
                          "efficiency": float(m),
                          "ci_lower": float(l), "ci_upper": float(h),
                          "kind": "forecast"})
    return pd.DataFrame(rows)


def _forecast_one(series, horizon, method, ci):
    series = np.asarray(series, float)
    series = series[np.isfinite(series)]
    if len(series) < 2:
        last = series[-1] if len(series) else 1.0
        return (np.full(horizon, last),
                np.full(horizon, last), np.full(horizon, last))
    if method == "naive":
        last = series[-1]
        return (np.full(horizon, last),
                np.full(horizon, last), np.full(horizon, last))
    if method == "linear":
        x = np.arange(len(series))
        slope, intercept = np.polyfit(x, series, 1)
        x_future = np.arange(len(series), len(series) + horizon)
        mean = intercept + slope * x_future
        # Crude CI from residual std
        resid = series - (intercept + slope * x)
        sd = float(resid.std(ddof=1)) if len(resid) > 1 else 0.05
        from scipy.stats import norm
        z = norm.ppf(0.5 + ci / 2)
        return mean, mean - z * sd, mean + z * sd
    # exp_smoothing (default)
    try:
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing
        model = SimpleExpSmoothing(series, initialization_method="estimated"
                                     ).fit(optimized=True)
        mean = model.forecast(horizon)
        # Residual-based CI
        resid = series - model.fittedvalues
        sd = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.05
        from scipy.stats import norm
        z = norm.ppf(0.5 + ci / 2)
        return np.asarray(mean), np.asarray(mean) - z * sd, np.asarray(mean) + z * sd
    except Exception:
        # Fall back to linear
        return _forecast_one(series, horizon, "linear", ci)


__all__ = ["forecast_efficiency_panel"]
