"""Publication-quality IEEE-style figures generated from verified experiment outputs."""

from .ieee_figures import generate_all_ieee_figures
from .upgrade_figures import generate_upgrade_figures

__all__ = ["generate_all_ieee_figures", "generate_upgrade_figures"]
