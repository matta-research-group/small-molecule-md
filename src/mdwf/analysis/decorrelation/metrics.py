"""Molecule-agnostic structural-decorrelation metrics for a molecular liquid / melt.

Every function works on plain NumPy arrays and makes no assumption about chemistry:
molecules are identified only by grouping atoms, and their orientation is taken from the
mass-weighted gyration tensor, so the same code applies to any species. Positions must be
*continuous* (molecules kept whole, centres of mass not wrapped into the periodic box), as
written by most MD engines when periodic wrapping is disabled; otherwise displacements are
meaningless.

Shapes
------
positions : (n_molecules, n_atoms_per_molecule, 3)
masses    : (n_atoms_per_molecule,) or (n_molecules, n_atoms_per_molecule)

For a mixture of different molecules, call these per species and combine (e.g. average the
per-species MSD/d^2), since a single length scale is not meaningful across species.
"""
from __future__ import annotations

import numpy as np


def centers_of_mass(positions, masses):
    """Per-molecule mass-weighted centre of mass -> (n_molecules, 3)."""
    positions = np.asarray(positions, float)
    masses = np.asarray(masses, float)
    if masses.ndim == 1:
        masses = np.broadcast_to(masses, positions.shape[:2])
    w = masses[..., None]
    return (positions * w).sum(axis=1) / w.sum(axis=1)


def principal_axes(positions, masses):
    """Unit vector of each molecule's largest-spread axis (gyration-tensor eigenvector).

    The sign is arbitrary; use only through quantities even in the sign, e.g. ``p2_orientation``.
    For near-spherical molecules the axis is ill-defined and the orientational signal is weak.
    """
    positions = np.asarray(positions, float)
    masses = np.asarray(masses, float)
    if masses.ndim == 1:
        masses = np.broadcast_to(masses, positions.shape[:2])
    com = centers_of_mass(positions, masses)
    c = positions - com[:, None, :]
    g = np.einsum("ma,mai,maj->mij", masses, c, c) / masses.sum(1)[:, None, None]
    _, vecs = np.linalg.eigh(g)          # ascending eigenvalues
    return vecs[:, :, -1]


def principal_axis_extent(positions, masses):
    """Length of each molecule along its own long axis (max-min projection) -> (n_molecules,)."""
    positions = np.asarray(positions, float)
    axes = principal_axes(positions, masses)
    com = centers_of_mass(positions, masses)
    proj = np.einsum("mai,mi->ma", positions - com[:, None, :], axes)
    return proj.max(axis=1) - proj.min(axis=1)


def characteristic_length(positions, masses):
    """A single molecular length scale d for the system: the median per-molecule long-axis extent.

    This is the natural unit for "a molecule has moved its own size". Alternatives (e.g. twice
    the radius of gyration) are equally valid; pass a fixed value to the gate to use your own.
    """
    return float(np.median(principal_axis_extent(positions, masses)))


def msd_from_reference(com, com_ref):
    """Mean squared COM displacement from a reference configuration (a cumulative measure).

    Cumulative (fixed reference), NOT a trailing-window value: it grows with time, so a slowly
    relaxing system keeps progressing toward the threshold instead of being stuck at a stationary
    diffusion *rate*. This distinction is why a window-based MSD must not be used as the gate.
    """
    com = np.asarray(com, float)
    com_ref = np.asarray(com_ref, float)
    return float(((com - com_ref) ** 2).sum(axis=-1).mean())


def p2_orientation(axes, axes_ref):
    """Second-Legendre orientational correlation <P2(u.u_ref)> in [-0.5, 1]; 0 = decorrelated."""
    dot = (np.asarray(axes, float) * np.asarray(axes_ref, float)).sum(axis=-1)
    return float((1.5 * dot ** 2 - 0.5).mean())


def two_half_drift_percent(values):
    """|mean(2nd half) - mean(1st half)| / |mean| x 100, a stationarity check for a scalar series
    (e.g. density or potential energy). Returns None for fewer than 10 samples."""
    v = np.asarray(values, float)
    if v.size < 10:
        return None
    half = v.size // 2
    m = v.mean()
    if m == 0:
        return None
    return float(abs(v[half:].mean() - v[:half].mean()) / abs(m) * 100.0)
