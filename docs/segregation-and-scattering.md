# Side-chain segregation & scattering analysis

Three offline readouts, computed over the 300 K production trajectory by `mdwf.analysis.run` (module
`mdwf.analysis.segregation`), that describe **how the backbone and the side chains arrange in space** —
the structural axis that, alongside π-stacking, governs organic mixed-conductor (OECT) behaviour:

| readout | what it answers | output |
|---|---|---|
| **Concentration structure factor** `S_cc(q)` | Is there mesoscale backbone/side-chain demixing, and on what length scale? | `sq_core_side.csv`, `summary.json → segregation.sq_core_side` |
| **X-ray powder** `I(q)` (GIWAXS-comparable) | Where are the lamellar (100) and π–π (010) peaks, in experimental units? | `iq_xray.csv`, `summary.json → segregation.giwaxs` |
| **Glycol-oxygen percolation** | Do the glycol chains form a connected (ion-transporting) network across the box? | `gl_*` columns in `series.csv`, `summary.json → segregation.glycol_percolation` |

These complement the **partial RDFs** already produced (`OO`, `CC`, `side|core_rings`, `ring/...`), which
give the *local* (radially-averaged, 2-body) picture but resolve neither the domain length scale nor
connectivity.

All three are **offline only** (run on the production DCD); they are not in the live in-MD analyzer, so
they add no cost to the simulation. They are enabled by default and configured under `segregation:` in
`config/analysis.yaml`.

---

## 1. Concentration structure factor `S_cc(q)` — the segregation length scale

**Idea.** Treat every atom as one of two species — **core** (backbone) or **side** (side-chain) — and
measure the composition fluctuations. In Bhatia–Thornton form, core atoms carry weight `+x_side` and side
atoms `-x_core` (with `x` the number fractions), so the `q = 0` forward-scattering term cancels and what
remains is pure demixing:

```
S_cc(q) = (1/N) · ⟨ | Σ_i w_i exp(i q·r_i) |² ⟩ ,   w = +x_side (core) / −x_core (side)
```

evaluated on the reciprocal-lattice vectors of the (cubic) box, `q = (2π/L)·(h,k,l)`, powder-averaged into
`|q|` bins and over frames.

**Reading it.** A homogeneous mix gives a flat `S_cc(q) ≈ x_core·x_side`. Mesoscale segregation puts a
**peak at low q**; its position `q*` is the dominant demixing length

```
d* = 2π / q*          (the simulation analogue of the GIWAXS lamellar spacing)
```

`segregation_peak` returns `q*`, `d*`, the baseline (high-q median), the **prominence ratio** (peak ÷
baseline, after 3-point smoothing), and `is_peak` — `True` only when the peak is a neighbour-supported
interior maximum **and** rises ≥ `1.5×` above the baseline. A flat/noisy `S_cc(q)` therefore correctly
reports `is_peak = False` (no mesoscale segregation).

**Why a separate contrast metric** (rather than reading the lamellar peak off the X-ray `I(q)`): the
core/side contrast isolates the segregation peak cleanly, where in the total X-ray signal it can sit on a
steep small-angle background. `S_cc(q)` is the more reliable *detector* of segregation; `I(q)` below is the
experiment-faithful *profile*.

**Config** (`segregation.sq`): `q_max` (default `1.0 Å⁻¹`, the lamellar window), `dq` (bin width),
`every_frames` / `max_frames` (S(q) is the costly part, so it is sampled on a stride and capped).

---

## 2. X-ray powder `I(q)` — comparing to experimental GIWAXS

**Idea.** The same reciprocal-sum, but weighting each atom by its **electron count** (atomic number `Z`)
instead of a concentration contrast, over **all heavy atoms**, out to `q_max ≈ 2.2 Å⁻¹` so the sum spans
both structural peaks:

```
I(q) = (1/N) · ⟨ | Σ_i Z_i exp(i q·r_i) |² ⟩
```

This is an **isotropically-averaged (powder) X-ray line cut**, directly overlayable on a radially-integrated
GIWAXS pattern. `giwaxs_peaks` assigns:

- **lamellar (100)** — low-q peak (default window `0.12–0.7 Å⁻¹`) → `lamellar_spacing_A`
- **π–π (010)** — high-q peak (default window `1.3–2.0 Å⁻¹`, ≈ 1.6–1.8 Å⁻¹ for ~3.6 Å stacks) → `pi_pi_spacing_A`

Each peak is reported with `q` in **Å⁻¹ and nm⁻¹** and `d` in **Å and nm** — the same conventions as the
SCE dataset's `lamellar_spacing` and `pi_pi_spacing` columns, so a candidate's simulated values slot
straight into that schema for comparison (e.g. *"lamellar (100) d = 2.1 nm, π–π (010) d = 3.7 Å"*).

**What is and isn't comparable to GIWAXS** (stated in the output `note`):

- ✅ **Peak positions / d-spacings** and relative intensities of the lamellar and π–π reflections.
- ❌ **2-D texture.** A bulk melt has no substrate, so `I(q)` is isotropic — it carries **no** in-plane
  (`q_xy`) vs out-of-plane (`q_z`) information, hence no face-on/edge-on orientation or Herman's parameter.
  Texture would require a thin-film-on-substrate simulation, which this pipeline does not do.
- **Electron weighting ≈ `Z`**, not the full Q-dependent (Cromer–Mann) form factor: faithful for peak
  positions and semi-quantitative for intensities. Use Cromer–Mann if you need quantitative intensities.
- **A melt gives broad halos, not sharp Bragg peaks** — positions still map to characteristic spacings.
  (Peak widths could give a Scherrer coherence length; not currently extracted.)
- **Finite box:** the lowest accessible `q` is `2π/L` (≈ 0.11 Å⁻¹ for `L ≈ 55 Å`), so lamellae up to ~`L`
  are resolvable — ample for the 1–3 nm range.

**Config** (`segregation.xray`): `enabled`, `q_max` (default `2.2 Å⁻¹`), `dq`. Sampled on the same frame
stride as `S_cc(q)`.

---

## 3. Glycol-oxygen percolation — the ion-channel proxy

**Idea.** For OECTs the glycol phase must be **connected** for ions to move. This uses the shared periodic
union-find + wrapping-vector percolation (`mdwf.analysis.percolation`, the same primitives as the aggregate
network) — but on the **ether-oxygen** atoms (`groups.oo_atoms`) instead of ring π-contacts. Two glycol oxygens within the contact cutoff
are joined (minimum image); each contact carries its integer box-image offset, and a contact that closes a
loop into a *different* periodic image is a **wrapping vector**. The rank of a component's wrapping vectors
is its percolation dimension:

- `gl_perco_dim` ∈ {0,1,2,3}: 0 = finite glycol pockets; 1 = a 1-D thread; 2 = a sheet; 3 = a fully
  box-spanning glycol network.
- `gl_percolating` (≥ 1-D) and `gl_percolating_3d`; `gl_spans_x/y/z` for the largest cluster;
  `gl_largest_o_cluster_frac`; `gl_frac_o_in_spanning`.

These are written per frame to `series.csv`; their frame-means appear in `summary.json →
segregation.glycol_percolation` (`frac_frames_percolating`, …). Only computed for **glycol-bearing**
molecules (molecules with ether oxygens); pure-alkyl molecules skip it.

**Contact cutoff (data-driven, with fallback).** By default (`segregation.glycol.cutoff_from_rdf: true`) the
cutoff is the **ether-oxygen (`OO`) RDF first-minimum**, read from `rdf_summary.json`. Because that RDF is
only finalised *after* the frame loop, the percolation reads the value written by a **prior** analysis run —
so the intended workflow is: **run the analysis once to generate the RDF, then re-run** and the glycol
percolation picks up the physically-motivated cutoff automatically. If no `rdf_summary.json` exists yet (the
first ever run), or its `OO.first_min_A` is missing/invalid, it **falls back** to the fixed
`segregation.glycol.cutoff_A` (default `5.5 Å`) — so the code never breaks. The cutoff actually used and its
source are recorded in `summary.json → segregation.glycol_percolation` (`cutoff_A`, `cutoff_source`). (A
generous fixed cutoff tends to saturate — every glycol melt fully percolates — which is why the RDF-derived
value is preferred once available.)

---

## Outputs summary

Written to the analysis output directory (`mols/<ID>/analysis_r<rep>/`):

- `sq_core_side.csv` — `q_invA, S_cc` (concentration structure factor)
- `iq_xray.csv` — `q_invA, I` (electron-weighted powder / GIWAXS line cut)
- `series.csv` — gains `gl_*` per-frame columns (glycol molecules)
- `summary.json → segregation`:
  - `sq_core_side`: `q_star_invA`, `d_star_A`, `baseline`, `prominence_ratio`, `is_peak`
  - `giwaxs`: `lamellar` / `pi_pi` peaks (q in Å⁻¹ & nm⁻¹, d in Å & nm), `lamellar_spacing_A`,
    `pi_pi_spacing_A`, `note`
  - `glycol_percolation`: frame-mean percolation stats + `cutoff_A` + `cutoff_source`

W&B (when enabled) logs the `S_cc(q)` and `I(q)` curves and the key scalars under `segregation/…`.

## Why this matters for OECTs

Maximising π-stacking alone favours tight, alkyl-like packing (good electronic coupling, poor ion uptake).
OECT performance needs **both** a connected conjugated network *and* a connected ionophilic (glycol)
network — the backbone/side-chain **segregation** that these metrics quantify. Reporting the π–π spacing,
the lamellar spacing, and the glycol percolation together gives the two-axis structural picture a
single aggregation number cannot.

## Testing

`tests/test_segregation.py` (synthetic): `S_cc(q)` recovers a known 20 Å lamella and reports no peak for a
homogeneous mix; the X-ray `I(q)` recovers both a 20 Å lamella and a 3.8 Å π-stack; glycol percolation
returns 1-D / none / 3-D for a spanning chain / compact blob / 3-D grid. Run with `pytest` in the analysis
env, or `PYTHONPATH=src python tests/test_segregation.py`.
