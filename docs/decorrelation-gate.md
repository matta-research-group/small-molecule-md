# Decorrelation gate — structural-decorrelation convergence for MD melts

Part of the `mdwf.analysis` package (`mdwf.analysis.decorrelation`): decides when a molecular **melt or
liquid** is actually equilibrated, by testing whether its **slow structural modes have decorrelated** — not
just whether density or potential energy have levelled off. The gate itself is dependency-light (NumPy only)
and **molecule-agnostic**: it knows nothing about chemistry, only how atoms are grouped into molecules.

## The problem

The usual convergence test for an equilibration run is "density (or potential energy) drift over
a trailing window is below some small threshold." Those are **fast** observables: in a hot melt
they saturate within a few nanoseconds, long before the configurations have actually rearranged.
A box can have perfectly flat density while its molecules have barely moved from their initial
packing and their orientations are still correlated with the starting frame. Gating on density
alone therefore:

- stops some systems before they are decorrelated (false "converged"), and
- hides the fact that different molecules need different amounts of time — exactly the signal a
  variable-length protocol is supposed to act on.

## The criterion

A segment is declared converged only when **all** of the following hold, and never before a
minimum time `min_time`:

1. **Density stationary** (necessary, cheap): trailing-window two-half drift `< density_max %`.
2. **Translational decorrelation**: the cumulative mean squared displacement of molecular centres
   of mass since the segment start reaches `msd_factor · d²`, where `d` is a molecular length
   scale. `msd_factor = 1` means "each molecule has, on average, diffused one molecular diameter"
   — enough to exchange its neighbour shell and lose memory of the initial packing.
3. **Orientational decorrelation**: the second-Legendre correlation of each molecule's long axis
   with its starting orientation, `⟨P₂(u·u_ref)⟩`, has fallen to `≤ orient_max` (≈ 0 = isotropic).

While any condition fails, the segment is extended by `extend_time`, up to `max_time`. Still
failing at `max_time` → `NOT_CONVERGED` (raise `max_time`, or accept a laxer threshold, and
resume). Molecules that relax slowly simply run longer; none is cut short.

### Why cumulative, not a trailing window

The displacement and orientation are measured **from a fixed reference (the segment start)**, so
they **grow with time**. A trailing-window MSD would instead measure a diffusion *rate*, which is
stationary — a slow system would fail it forever and hit `max_time` no matter how long it ran.
Using a cumulative measure is what lets "extend until decorrelated" actually work.

## Install

The gate lives inside this repository at `src/mdwf/analysis/decorrelation` (no separate package). From the
repository root:

```bash
pip install -e .              # installs mdwf; the gate itself needs only NumPy
pip install -e .[analysis]    # + MDAnalysis etc., if you read trajectories to feed it
pip install -e .[test]        # + pytest
```

## Offline use (on a finished trajectory)

Read the per-frame whole-molecule positions from a finished trajectory (e.g. with MDAnalysis) and hand them
to `analyse_series`, which replays the gate over the whole series — use it to **calibrate** `msd_factor` and
`min_time` before gating a live run (see below):

```python
from mdwf.analysis.decorrelation import analyse_series, GateConfig

reports = analyse_series(
    times,                       # (n_frames,) in any one time unit
    positions_iter,             # iterable of (n_molecules, n_atoms_per_molecule, 3), molecules whole
    masses,                     # (n_atoms_per_molecule,) or (n_molecules, n_atoms_per_molecule)
    GateConfig(min_time=20.0, max_time=150.0, extend_time=10.0, msd_factor=1.0, orient_max=0.1),
    densities=densities,        # optional (n_frames,)
)
for r in reports:               # each r has msd_over_d2, orientation_corr, density_drift_percent, status
    print(r.time, r.msd_over_d2, r.orientation_corr, r.status.name)
```

## Library use (online, inside any MD loop)

The core is engine-agnostic — hand it NumPy arrays. Pseudocode for one segment:

```python
from mdwf.analysis.decorrelation import ConvergenceGate, GateConfig, Status

gate = ConvergenceGate(GateConfig(
    min_time=20.0, max_time=150.0, extend_time=10.0,   # any one time unit, used consistently
    msd_factor=1.0, orient_max=0.1, density_drift_max_percent=0.5,
))

positions = get_positions()            # (n_molecules, n_atoms_per_molecule, 3), molecules whole
gate.set_reference(positions, masses)  # masses: (n_atoms_per_molecule,) or (n_molecules, n_atoms)

while True:
    run_md(for=check_interval)
    gate.record_density(time, current_density())        # optional
    report = gate.evaluate(time, get_positions(), masses)
    if report.status is Status.CONVERGED:
        break
    if report.status is Status.NOT_CONVERGED:
        raise RuntimeError("segment did not decorrelate within max_time")
    # else EQUILIBRATING: keep going (report.next_target_time is the next check)
```

`Report` exposes everything for logging: `msd`, `msd_over_d2`, `orientation_corr`,
`density_drift_percent`, `characteristic_length`, the three `*_ok` flags and `status`.

## Choosing the parameters (calibration recipe)

1. Run one equilibration longer than you think you need, saving frames every ~50–100 ps.
2. `analyse_series` (offline, in Python) and look at `msd/d²` and
   `orientation_corr` versus time for each species.
3. Pick `msd_factor` (1.0 is a good default — one molecular diameter), confirm `orient_max`
   (0.1 is usually already met once translation is satisfied), and set `min_time` below the
   fastest system and `max_time` safely above the slowest. Check that the slowest system reaches
   the threshold well inside `max_time`.

`d` (the molecular length scale) defaults to the median per-molecule extent along its own long
axis, computed from the reference frame. Override it with `characteristic_length` if you prefer a
fixed value (e.g. twice the radius of gyration, or a known molecular length).

## Inputs and assumptions

- **Coordinates must be continuous** — molecules kept whole and centres of mass not wrapped into
  the periodic box (set your engine's "enforce periodic box" off when writing frames). Wrapped
  coordinates make displacements meaningless.
- **Identical molecules** per call. For a mixture, call per species and combine (e.g. require each
  species' `msd/d²` to pass), since one length scale is not meaningful across species.
- Orientation uses the mass-weighted gyration-tensor long axis; for near-spherical molecules it is
  ill-defined and the orientational term carries little information — rely on translation there.
- Under NPT the box breathes; once density has converged this adds only stationary noise to the
  COM displacement, which the two-half density check already guards.

## Testing

```bash
pytest
```

The tests are synthetic (Brownian centres of mass, tumbling rods) and need only NumPy.

## License

MIT. See [LICENSE](LICENSE).
