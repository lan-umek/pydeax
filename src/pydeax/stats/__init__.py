"""
Statistical companions to DEA efficiency.

This module brings together everything you typically want to do *after*
running a DEA model: explore relationships between variables and the
efficiency score, regress efficiency on environmental factors, compare
groups (e.g. efficient vs inefficient), and probe robustness.

Most other DEA tools stop at producing the efficiency score.  pydeax goes
further with:

* :func:`correlation_matrix` — pairwise Pearson / Spearman / Kendall
  correlations with significance.
* :func:`correlation_with_efficiency` — focused view of how each variable
  correlates with the efficiency score.
* :func:`compare_groups` — automatic t-test / Welch / Mann-Whitney /
  one-way ANOVA / Kruskal-Wallis with effect size.
* :func:`compare_efficient_vs_inefficient` — convenience wrapper that
  splits DMUs into efficient (eff = 1) vs inefficient and compares.
* :func:`ols_efficiency` — OLS regression of efficiency on Z.
* :func:`tobit_efficiency` — censored Tobit regression for efficiency
  bounded in [0, 1].
* :func:`logit_efficiency` — binary "efficient yes/no" logistic.
* :func:`distribution_tests` — Shapiro-Wilk, Anderson-Darling, KS,
  efficient-vs-inefficient distribution comparison.
* :func:`jackknife` — remove each DMU and re-score the rest.
* :func:`variable_importance` — drop each input/output and measure the
  effect on the mean efficiency.

Plus visualisations in :mod:`pydeax.stats.viz`:
:func:`plot_correlation_heatmap`, :func:`plot_scatter_matrix`,
:func:`plot_group_comparison`, :func:`plot_qq`, :func:`plot_coef`.
"""

from .correlations import correlation_matrix, correlation_with_efficiency
from .group_tests import compare_groups, compare_efficient_vs_inefficient
from .regressions import ols_efficiency, tobit_efficiency, logit_efficiency
from .distribution import distribution_tests
from .sensitivity import jackknife, variable_importance
from .dea_tests import (banker_rts_test, simar_wilson_rts_test,
                          banker_group_test, ks_efficiency_test,
                          mannwhitney_efficiency_test, li_density_test)
from .anomaly import detect_anomalies
from .forecasting import forecast_efficiency_panel
from .dominance import first_order_dominance, second_order_dominance
from . import viz

__all__ = [
    "correlation_matrix", "correlation_with_efficiency",
    "compare_groups", "compare_efficient_vs_inefficient",
    "ols_efficiency", "tobit_efficiency", "logit_efficiency",
    "distribution_tests",
    "jackknife", "variable_importance",
    # DEA-specific hypothesis tests
    "banker_rts_test", "simar_wilson_rts_test",
    "banker_group_test", "ks_efficiency_test",
    "mannwhitney_efficiency_test", "li_density_test",
    # cat-9 statistical extensions
    "detect_anomalies",
    "forecast_efficiency_panel",
    "first_order_dominance", "second_order_dominance",
    "viz",
]
