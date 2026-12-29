"""decorrgate -- a molecule-agnostic structural-decorrelation convergence gate for MD melts.

See the README for the method. Public API:

    from mdwf.decorr import ConvergenceGate, GateConfig, Status, analyse_series
    from mdwf.decorr import metrics
"""
from .gate import ConvergenceGate, GateConfig, Report, Status, analyse_series
from . import metrics

__all__ = ["ConvergenceGate", "GateConfig", "Report", "Status", "analyse_series", "metrics"]
__version__ = "0.1.0"
