"""pydeax - comprehensive Data Envelopment Analysis toolkit."""

__version__ = "0.1.0"

from ._result import DEAResult, MalmquistResult
from ._lp import set_default_solver, get_default_solver
from .models.radial import ccr, bcc, nirs, ndrs
from .models.fdh import fdh
from .models.additive import additive
from .models.sbm import sbm
from .models.ddf import ddf
from .models.russell import russell, erm
from .models.super_efficiency import super_efficiency
from .models.cross_efficiency import cross_efficiency
from .models.undesirable import undesirable_sz
from .models.weight_restrictions import ccr_with_weight_restrictions
from .models.malmquist import malmquist
from .models.window import window_analysis
from .models.dynamic import dynamic_dea
from .models.two_stage import two_stage_relational
from .models.three_stage import three_stage
from .models.network import network_sbm
from .models.fuzzy import fuzzy_alpha_cut
from .models.stochastic import chance_constrained
from .models.bootstrap import simar_wilson_bootstrap
from .models.negative import rdm, modified_sbm
from .models.probabilistic import (order_m, order_alpha,
                                     conditional_order_m,
                                     conditional_order_alpha)
from .models.inverse import (inverse_input_change, inverse_output_change,
                              inverse_target_outputs)
from .models.centralized import centralized_input, centralized_output
from .models.csw import csw_aggregate, csw_max_min
from .models.goal_programming import (goal_programming_dea,
                                        goal_programming_dea_panel)
from .models.productivity import hicks_moorsteen, fare_primont
from .models.game_cross import game_cross_efficiency, maverick_index
from .models.imprecise import imprecise_dea
from .models.super_sbm import super_sbm
from .models.dynamic_sbm import dynamic_sbm
from .models.extensions import (super_efficiency_ap, csw_compromise,
                                  dual_frontier, cone_ratio_ccr,
                                  categorical_dea)
from .experiment import Experiment, ExperimentResult
from .post import returns_to_scale, simar_wilson_regression
from . import stats
from . import xai
from . import ml
from . import causal
from . import composite
from . import report
from . import scenario
from . import impute
from . import templates
from . import io as data_io
from . import preprocess

__all__ = [
    "DEAResult", "MalmquistResult",
    "set_default_solver", "get_default_solver",
    # radial
    "ccr", "bcc", "nirs", "ndrs", "fdh",
    # non-radial
    "additive", "sbm", "ddf", "russell", "erm",
    # extensions
    "super_efficiency", "cross_efficiency",
    "undesirable_sz", "ccr_with_weight_restrictions",
    # time / panel
    "malmquist", "window_analysis", "dynamic_dea",
    # multi-stage / network
    "two_stage_relational", "three_stage", "network_sbm",
    # fuzzy / stochastic / bootstrap
    "fuzzy_alpha_cut", "chance_constrained", "simar_wilson_bootstrap",
    # negative-data models
    "rdm", "modified_sbm",
    # probabilistic / partial frontiers
    "order_m", "order_alpha",
    "conditional_order_m", "conditional_order_alpha",
    # inverse DEA
    "inverse_input_change", "inverse_output_change",
    "inverse_target_outputs",
    # centralized resource allocation
    "centralized_input", "centralized_output",
    # common set of weights
    "csw_aggregate", "csw_max_min",
    # goal programming DEA
    "goal_programming_dea", "goal_programming_dea_panel",
    # productivity indices
    "hicks_moorsteen", "fare_primont",
    # game-theoretic / interval / super-eff
    "game_cross_efficiency", "maverick_index",
    "imprecise_dea", "super_sbm",
    # dynamic
    "dynamic_sbm",
    # cat-3a extensions
    "super_efficiency_ap", "csw_compromise",
    "dual_frontier", "cone_ratio_ccr", "categorical_dea",
    # experiment / reproducibility
    "Experiment", "ExperimentResult",
    # post-DEA
    "returns_to_scale", "simar_wilson_regression",
    # extension modules
    "stats", "xai", "ml", "causal", "composite", "report", "scenario",
]
__version__ = "0.1.0"
