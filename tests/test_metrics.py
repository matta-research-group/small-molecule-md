"""Synthetic sanity tests (NumPy only, no MD engine or trajectory files)."""
import numpy as np

from mdwf.analysis.decorrelation import ConvergenceGate, GateConfig, Status, analyse_series
from mdwf.analysis.decorrelation import metrics


def _rod(n_mol, length, axis, rng, jitter=0.02):
    """n_mol identical 2-atom rods of the given length along `axis`, lightly jittered."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    base = np.stack([-0.5 * length * axis, 0.5 * length * axis])          # (2,3)
    pos = np.broadcast_to(base, (n_mol, 2, 3)) + rng.normal(0, jitter, (n_mol, 2, 3))
    return pos


def test_com_and_axis():
    rng = np.random.default_rng(0)
    pos = _rod(50, 2.0, [0, 0, 1], rng, jitter=0.0) + np.array([1.0, 2.0, 3.0])
    masses = np.ones(2)
    com = metrics.centers_of_mass(pos, masses)
    assert np.allclose(com, [1.0, 2.0, 3.0], atol=1e-6)
    axes = metrics.principal_axes(pos, masses)
    assert np.allclose(np.abs(axes @ np.array([0, 0, 1.0])), 1.0, atol=1e-6)


def test_characteristic_length_is_rod_length():
    rng = np.random.default_rng(1)
    pos = _rod(100, 3.0, [1, 0, 0], rng, jitter=0.0)
    d = metrics.characteristic_length(pos, np.ones(2))
    assert abs(d - 3.0) < 1e-6


def test_orientation_correlation_bounds():
    rng = np.random.default_rng(2)
    masses = np.ones(2)
    aligned = _rod(200, 2.0, [0, 0, 1], rng, jitter=0.0)
    ax = metrics.principal_axes(aligned, masses)
    assert metrics.p2_orientation(ax, ax) > 0.999                          # self-correlation = 1
    # isotropic orientations -> correlation near 0
    rnd = rng.normal(0, 1, (5000, 3)); rnd /= np.linalg.norm(rnd, axis=1)[:, None]
    ref = np.tile([0, 0, 1.0], (5000, 1))
    assert abs(metrics.p2_orientation(rnd, ref)) < 0.05


def test_cumulative_msd_grows_and_gate_converges():
    rng = np.random.default_rng(3)
    n_mol, n_frames, d = 300, 120, 1.0
    masses = np.ones(2)
    # Brownian COM random walk; rods also tumble so orientation decorrelates
    step = 0.07                                                            # MSD ~ 3*step^2 per frame
    com = np.zeros((n_mol, 3))
    times, frames = [], []
    for i in range(n_frames):
        com = com + rng.normal(0, step, (n_mol, 3))
        axis = rng.normal(0, 1, (n_mol, 3)); axis /= np.linalg.norm(axis, axis=1)[:, None]
        half = 0.5 * d * axis                                              # (n_mol,3)
        ends = np.stack([-half, half])                                     # (2,n_mol,3)
        pos = np.transpose(ends, (1, 0, 2)) + com[:, None, :]             # (n_mol,2,3)
        times.append(float(i)); frames.append(pos)
    cfg = GateConfig(min_time=10, max_time=119, extend_time=5, msd_factor=1.0, orient_max=0.1,
                     characteristic_length=d)
    converged_at, reports = analyse_series(times, frames, masses, cfg)
    assert reports[-1].msd_over_d2 > reports[10].msd_over_d2                # cumulative MSD grows
    assert converged_at is not None and converged_at >= cfg.min_time
    assert reports[-1].status in (Status.CONVERGED, Status.EQUILIBRATING)


def test_gate_not_converged_when_frozen():
    rng = np.random.default_rng(4)
    masses = np.ones(2)
    pos = _rod(100, 2.0, [0, 0, 1], rng, jitter=0.0)                       # same frozen config forever
    times = list(range(60))
    frames = [pos.copy() for _ in times]
    cfg = GateConfig(min_time=10, max_time=50, extend_time=10, msd_factor=1.0, characteristic_length=2.0)
    converged_at, reports = analyse_series(times, frames, masses, cfg)
    assert converged_at is None                                            # no displacement -> never decorrelates
    assert reports[-1].status == Status.NOT_CONVERGED
