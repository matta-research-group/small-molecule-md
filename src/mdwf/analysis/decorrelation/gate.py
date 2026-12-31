"""A convergence gate that declares a molecular melt/liquid equilibrated only when its slow
structural modes have decorrelated, not merely when density or energy have levelled off.

Criteria (all must hold, evaluated no earlier than ``min_time``):
  1. density stationary        -- necessary, fast: trailing-window two-half drift < threshold;
  2. translational decorrelation -- cumulative mean COM displacement >= msd_factor * d^2;
  3. orientational decorrelation -- |<P2(u.u_ref)>| <= orient_max.
Until all hold the segment is extended by ``extend_time`` up to ``max_time``; still failing at
``max_time`` -> NOT_CONVERGED (raise max_time, or accept a laxer threshold, and resume).

The gate is engine-agnostic: feed it reference + current positions (NumPy) each check. Density is
optional -- supply samples if you want the gate to enforce it, or enforce it yourself and leave it
out. Nothing here is specific to any molecule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .metrics import (centers_of_mass, characteristic_length, msd_from_reference,
                      p2_orientation, principal_axes, two_half_drift_percent)


class Status(str, Enum):
    EQUILIBRATING = "equilibrating"   # keep running (either below min_time or extending)
    CONVERGED = "converged"
    NOT_CONVERGED = "not_converged"   # reached max_time without decorrelating


@dataclass
class GateConfig:
    """All times share one unit (ns, ps, steps -- your choice); keep it consistent."""
    min_time: float                       # earliest a check can pass (floor)
    max_time: float                       # give up past this
    extend_time: float                    # increment added on each failed check
    msd_factor: float = 1.0               # translational threshold, in units of d^2
    orient_max: float = 0.1               # orientational-correlation threshold
    density_drift_max_percent: float = 0.5
    density_window: float | None = None   # trailing window for the density test; None = all samples
    characteristic_length: float | None = None  # d; None -> computed from the reference frame


@dataclass
class Report:
    time: float
    status: Status
    decorrelated: bool
    msd: float
    msd_over_d2: float
    orientation_corr: float
    density_drift_percent: float | None
    characteristic_length: float
    translational_ok: bool
    rotational_ok: bool
    density_ok: bool
    next_target_time: float | None        # time of the next check if still extending


class ConvergenceGate:
    def __init__(self, config: GateConfig):
        self.cfg = config
        self._ref_com = None
        self._ref_axes = None
        self._d = config.characteristic_length
        self._density: list[tuple[float, float]] = []

    # -- segment lifecycle -------------------------------------------------
    def set_reference(self, positions, masses):
        """Call once at the start of the segment being gated."""
        self._ref_com = centers_of_mass(positions, masses)
        self._ref_axes = principal_axes(positions, masses)
        if self._d is None:
            self._d = characteristic_length(positions, masses)
        self._density.clear()

    def record_density(self, time, density):
        """Optional: feed density samples between checks so the gate can test stationarity."""
        self._density.append((float(time), float(density)))

    # -- evaluation --------------------------------------------------------
    def evaluate(self, time, positions, masses) -> Report:
        if self._ref_com is None:
            raise RuntimeError("call set_reference() at the segment start before evaluate()")
        com = centers_of_mass(positions, masses)
        axes = principal_axes(positions, masses)
        msd = msd_from_reference(com, self._ref_com)
        oc = p2_orientation(axes, self._ref_axes)
        d2 = self._d * self._d
        drift = self._density_drift()
        trans_ok = msd >= self.cfg.msd_factor * d2
        rot_ok = abs(oc) <= self.cfg.orient_max
        dens_ok = drift is None or drift < self.cfg.density_drift_max_percent
        decorr = bool(trans_ok and rot_ok and dens_ok)
        status, nxt = self._decide(time, decorr)
        return Report(time, status, decorr, msd, msd / d2, oc, drift, self._d,
                      trans_ok, rot_ok, dens_ok, nxt)

    def _density_drift(self):
        if not self._density:
            return None
        series = self._density
        if self.cfg.density_window is not None:
            t_end = series[-1][0]
            series = [s for s in series if s[0] > t_end - self.cfg.density_window]
        return two_half_drift_percent([r for _, r in series])

    def _decide(self, time, decorrelated):
        if time < self.cfg.min_time:
            return Status.EQUILIBRATING, self.cfg.min_time
        if decorrelated:
            return Status.CONVERGED, None
        nxt = time + self.cfg.extend_time
        if nxt > self.cfg.max_time + 1e-9:
            return Status.NOT_CONVERGED, None
        return Status.EQUILIBRATING, nxt


def analyse_series(times, positions_iter, masses, config: GateConfig, densities=None):
    """Offline: replay a finished trajectory and report the first time the criteria are met.

    times            : sequence of frame times (same unit as config)
    positions_iter   : iterable yielding (n_molecules, n_atoms, 3) per frame, frame 0 = reference
    masses           : (n_atoms,) or (n_molecules, n_atoms)
    densities        : optional per-frame density (same length as times)

    Returns (converged_time | None, [Report, ...]). Useful for calibrating msd_factor / min_time
    before wiring the gate into a run: inspect msd_over_d2 and orientation_corr over time.
    """
    gate = ConvergenceGate(config)
    reports = []
    converged_at = None
    for i, (t, pos) in enumerate(zip(times, positions_iter)):
        if i == 0:
            gate.set_reference(pos, masses)
        if densities is not None:
            gate.record_density(t, densities[i])
        rep = gate.evaluate(t, pos, masses)
        reports.append(rep)
        if converged_at is None and rep.decorrelated and t >= config.min_time:
            converged_at = t
    return converged_at, reports
