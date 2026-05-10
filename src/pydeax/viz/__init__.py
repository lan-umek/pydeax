"""matplotlib visualisations for pydeax."""

from .efficiency import plot_efficiency_bar, plot_efficiency_box
from .frontier import plot_frontier_2d
from .reference_set import plot_reference_set
from .slacks import plot_slack_chart
from .malmquist_plot import plot_malmquist
from .network_plot import plot_network_diagram
from .dashboard import dashboard

__all__ = [
    "plot_efficiency_bar", "plot_efficiency_box",
    "plot_frontier_2d", "plot_reference_set",
    "plot_slack_chart", "plot_malmquist",
    "plot_network_diagram", "dashboard",
]

from . import interactive
