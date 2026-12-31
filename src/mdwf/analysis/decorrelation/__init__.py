"""Structural-decorrelation convergence gate -- part of the mdwf analysis package (not a standalone tool).

Decides when an MD melt has structurally decorrelated (cumulative centre-of-mass displacement +
orientational decorrelation + density drift), so a melt runs until its configurations are genuinely
independent. See docs/decorrelation-gate.md.

    from mdwf.analysis.decorrelation import ConvergenceGate, GateConfig, Status, analyse_series
    from mdwf.analysis.decorrelation import metrics
"""
from .gate import ConvergenceGate, GateConfig, Report, Status, analyse_series
from . import metrics

__all__ = ["ConvergenceGate", "GateConfig", "Report", "Status", "analyse_series", "metrics"]
