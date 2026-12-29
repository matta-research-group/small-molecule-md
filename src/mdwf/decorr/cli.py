"""Command-line tool: replay a finished trajectory and report when a melt decorrelated.

    decorrgate analyse --topology packed.pdb --trajectory traj.dcd --n-molecules 100 \
        --min-time 20 --max-time 150 --extend 10 --f 1.0 [--dt 100] [--density-csv d.csv]

Reads trajectories through MDAnalysis (an optional dependency). Assumes identical molecules
(a melt of one species): atoms are split into n-molecules equal contiguous blocks. For other
layouts, import the library and build the per-frame arrays yourself.
"""
from __future__ import annotations

import argparse
import csv
import sys

import numpy as np

from .gate import GateConfig, analyse_series


def _load(topology, trajectory, n_molecules):
    import MDAnalysis as mda          # imported lazily so the core library needs only NumPy
    u = mda.Universe(topology, trajectory)
    n_atoms = len(u.atoms)
    if n_atoms % n_molecules:
        sys.exit(f"{n_atoms} atoms not divisible by {n_molecules} molecules")
    n_per = n_atoms // n_molecules
    masses = u.atoms.masses.reshape(n_molecules, n_per)
    return u, n_per, masses


def main(argv=None):
    ap = argparse.ArgumentParser(prog="decorrgate", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyse", help="report the decorrelation of a trajectory")
    a.add_argument("--topology", required=True)
    a.add_argument("--trajectory", required=True)
    a.add_argument("--n-molecules", type=int, required=True)
    a.add_argument("--min-time", type=float, required=True, help="floor, in ns")
    a.add_argument("--max-time", type=float, required=True, help="in ns")
    a.add_argument("--extend", type=float, required=True, help="in ns")
    a.add_argument("--f", type=float, default=1.0, help="translational threshold in d^2 (default 1.0)")
    a.add_argument("--orient-max", type=float, default=0.1)
    a.add_argument("--density-max", type=float, default=0.5, help="density drift %% threshold")
    a.add_argument("--density-window", type=float, default=None, help="trailing window for density, ns")
    a.add_argument("--char-length", type=float, default=None, help="fix d (nm); default auto")
    a.add_argument("--dt", type=float, default=None, help="ps per frame if the trajectory lacks times")
    a.add_argument("--density-csv", default=None, help="CSV with columns time_ns,density")
    args = ap.parse_args(argv)

    u, _, masses = _load(args.topology, args.trajectory, args.n_molecules)
    times, frames = [], []
    for i, ts in enumerate(u.trajectory):
        t_ns = (i * args.dt / 1000.0) if args.dt else ts.time / 1000.0
        times.append(t_ns)
        frames.append(ts.positions.reshape(args.n_molecules, -1, 3) / 10.0)   # Angstrom -> nm

    densities = None
    if args.density_csv:
        rows = list(csv.DictReader(open(args.density_csv)))
        densities = [float(r[list(r)[1]]) for r in rows][:len(times)]

    cfg = GateConfig(min_time=args.min_time, max_time=args.max_time, extend_time=args.extend,
                     msd_factor=args.f, orient_max=args.orient_max,
                     density_drift_max_percent=args.density_max, density_window=args.density_window,
                     characteristic_length=args.char_length)
    converged_at, reports = analyse_series(times, frames, masses, cfg, densities)

    d = reports[0].characteristic_length
    print(f"characteristic length d = {d:.3f} nm; threshold = {args.f} d^2 = {args.f * d * d:.3f} nm^2")
    print(f"{'t':>8} {'msd/d2':>8} {'orient':>8} {'dens%':>7} {'decorr':>7}")
    for r in reports:
        dd = "-" if r.density_drift_percent is None else f"{r.density_drift_percent:.3f}"
        print(f"{r.time:8.2f} {r.msd_over_d2:8.3f} {r.orientation_corr:8.3f} {dd:>7} {str(r.decorrelated):>7}")
    if converged_at is None:
        print(f"\nVERDICT: NOT converged within max_time={args.max_time} "
              f"(final msd/d2={reports[-1].msd_over_d2:.2f}); raise max_time or relax --f.")
        return 1
    print(f"\nVERDICT: decorrelated at t = {converged_at:.2f} (floor {args.min_time}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
