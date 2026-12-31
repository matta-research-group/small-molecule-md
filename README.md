# small-molecule-md

A reproducible workflow for bulk MD simulations of organic small molecules — conjugated
cores carrying different side chains. It automates the whole
pipeline from SMILES to analysed trajectories, with convergence-controlled equilibration and
per-molecule provenance. The workflow is molecule-agnostic: you provide your SMILES in a CSV and
everything else is driven by config files.

Built and run on the **KCL CREATE** HPC cluster; cluster-specific settings are defined via
a `.yaml` file, so it can be easily adapted for another SLURM cluster.

## What it does

```
 prepare ─▶ presto_fit ─▶ build ─▶ pack ─▶ anneal ──────────▶ production ──────▶ analysis
 (SMILES    (bespoke     (assign  (packmol (minimise, heat,     (cool to 300 K,   (aggregation,
  preflight, torsions on  force    box at   NPT compress + NPT   NPT equilibrate,  RDF, π-stacking,
  truncate   truncated    field,   low ρ)   melt, both with a    then production)   order parameters,
  side       core via               )       convergence gate,                      Tg) 
  chains)    presto)                         saving decorrelated
                                             snapshots per replica)
```

- **Bespoke torsions** are fitted once per unique truncated core ([presto](https://github.com/cole-group/presto)), then transferred, so molecules sharing the same core reuse one fit.
- **Equilibration is convergence-controlled**, not fixed-length: each adaptive segment runs a
  minimum time, then a density-drift test on a trailing window; if it fails the segment extends
  up to a cap. Slow molecules get more time; none is cut short. See *Convergence & checks*.
- **Replicas** start from decorrelated snapshots saved during the hot stage, so adding replicas
  never re-runs the expensive hot stage.
- Every run records its own **provenance and convergence** (`final_checks.json`, including a
  `convergence_summary` per adaptive segment) and, from the cooling curve, where the system
  **vitrifies** relative to the production temperature (`tg_summary.json`).

## Repository layout

```
config/            all settings (edit these, not the code)
  paths.yaml         cluster paths, env names, package name  ($USER is expanded)
  cluster.yaml       Slurm resources per stage, partitions, account, GPU excludes
  pack.yaml          packmol box settings
  analysis.yaml      analysis thresholds and selections
  protocols/         anneal.yaml, production.yaml (segments + convergence), test/ (quick versions)
  molecules/         your input CSVs; template.csv shows the format
scripts/           submit_pipeline.py (the entry point), protocol_check.py, sync_results.sh, export_viz.py, ...
slurm/             one *.sbatch per stage + common.sh (shared bash); runs from source via PYTHONPATH
src/mdwf/          the pipeline package (prepare, build, pack, presto_job, restraints, md/runner)
src/mdwf/analysis/ one analysis package: frame, groups, percolation (shared), network, segregation,
                   decorrelation (the convergence gate), tg_umap, run (the offline driver)
notebooks/         box_viewer.py — interactive 3D viewer for exported boxes (marimo + MolecularNodes)
tests/             unit tests (decorrelation gate; segregation / scattering metrics)
envs/              openmm_prod.yml (conda/mamba spec) + install_envs.sh
docs/              extended docs
```

## Requirements and install

1. **Environments** (install in scratch, inside a compute job — login nodes kill long processes):
   ```bash
   srun -p gpu --gres=gpu:1 -c 8 --mem=32G -t 02:00:00 --pty /bin/bash -l
   bash envs/install_envs.sh md        # the OpenMM/OpenFF/analysis env from envs/openmm_prod.yml
   ```
   Torsion fitting uses **presto** in its *own* pixi env (CUDA ≥ 12.9); `install_envs.sh presto`
   sets it up. See the comments at the top of `envs/install_envs.sh`.
2. **The package** is run from source — `slurm/common.sh` puts `src/` on `PYTHONPATH`, so no install
   is needed on the cluster. For local use (e.g. the gate, the notebook): `pip install -e .`.
3. **Configure** `config/paths.yaml` (env names, scratch paths — already `$USER`-based) and
   `config/cluster.yaml` (partitions, account, time/memory per stage) for your cluster.

## Quickstart

```bash
# 1. describe your molecules (see config/molecules/template.csv for the columns)
#    id,smiles,core,side_chain,name

# 2. preflight + freeze inputs + submit stage 1
python scripts/submit_pipeline.py --phase prepare --molecules config/molecules/my_set.csv --auto
#    --auto chains the rest automatically; omit it to inspect, then:

# 3. run everything still missing (presto_fit -> build -> pack -> anneal -> production -> analysis)
python scripts/submit_pipeline.py --phase rest --run-root runs/my_set

# useful flags
python scripts/submit_pipeline.py --status --run-root runs/my_set        # marker table
python scripts/submit_pipeline.py --phase rest --dry-run ...             # print sbatch commands, submit nothing
python scripts/submit_pipeline.py --phase rest --replicas 3 ...          # N replicas (reuses hot-stage snapshots)
python scripts/submit_pipeline.py --phase rest --md-grouping single ...  # one molecule per GPU (default groups a core's variants)
```

Stages whose `DONE` marker exists are skipped, so re-running attaches only what is missing. An MD
job that hits the wall time checkpoints, exits, and resubmits itself.

## Convergence & checks

Equilibration segments (`compress`, `melt`, `equilibrate`) run `min_ns`, then test **density drift**
`|mean(2nd half) − mean(1st half)| / mean` over a trailing window against `max_drift_percent`;
failing, they extend by `extend_ns` up to `max_ns`, else the molecule is flagged not-converged.
Thresholds and lengths are in `config/protocols/*.yaml`.

- `final_checks.json` per run includes a **`convergence_summary`**: for each adaptive segment, the
  threshold, how many checks/extensions, whether it converged and at what time, and the margin.
- `tg_summary.json` records a **`vitrification`** block: the glass-transition estimate(s) and how
  far the production temperature sits below the molecule's own Tg.

**Density/energy are fast observables** and can report "converged" while the liquid's slow
structural modes are still relaxing. For melts where that matters, `mdwf.analysis.decorrelation` adds a
**structural-decorrelation gate** (cumulative centre-of-mass displacement + orientational
decorrelation) that keeps a melt running until configurations are decorrelated. See **[docs/decorrelation-gate.md](docs/decorrelation-gate.md)**.

## Analysis and visualisation

The analysis stage (and an optional in-run live analysis) computes aggregation (union-find cluster
sizes), π-stacking (face-to-face / T-shaped), nematic order parameters, RDFs, side-chain
end-to-end distributions, and a per-molecule glass transition (UMAP method) with a density
cross-check. Ring detection is automatic; thresholds and selections are in `config/analysis.yaml`.

**Aggregate-network analysis** (`mdwf.analysis.network.NetworkAnalyzer`, also runnable via
`scripts/analyze_network.py`) builds a per-frame graph from the face-to-face π-stacking contacts:
largest-aggregate tracking, node statistics (degree, clustering, assortativity, betweenness,
articulation points), cross-frame Jaccard similarity of the largest cluster, and **3D percolation**
— a periodic union-find records wrapping vectors so a cluster that spans the box is flagged (0/1/2/3D)
rather than missed. Needs `networkx` (in the `[analysis]` extra).

**Side-chain segregation & scattering** (`mdwf.analysis.segregation`) adds the structural axis that sits
alongside π-stacking: the core-vs-side concentration structure factor **S_cc(q)** (low-q peak → segregation
/ lamellar length `d = 2π/q*`), an electron-weighted powder **I(q)** with the lamellar (100) and π–π (010)
peaks and d-spacings **reported in GIWAXS conventions** (q in Å⁻¹/nm⁻¹, d in Å/nm — matching experimental
`lamellar_spacing` / `pi_pi_spacing`), and **glycol-oxygen percolation** (does the glycol phase span the box
— an ion-channel connectivity proxy for OECTs). See **[docs/segregation-and-scattering.md](docs/segregation-and-scattering.md)**.

`notebooks/box_viewer.py` (marimo + MolecularNodes) is an interactive 3D viewer for boxes exported
with `scripts/export_viz.py`. `scripts/sync_results.sh` pulls the small analysis outputs to a local
`results/` for plotting (set `CREATE_USER` and `CREATE_RUNS`).

## Adapting it to your molecules

Everything molecule-specific is **data**, not code:

- **Molecules**: your CSV (`id,smiles,core,side_chain,name`). Preflight checks elements, caps, and
  defined stereo; side chains are truncated to a cap for the torsion fit and transferred back.
- **Protocols**: segment temperatures, pressures, rates, lengths and convergence thresholds in
  `config/protocols/`.
- **Analysis**: π-stacking geometry, RDF atom selections by side-chain type, strides in
  `config/analysis.yaml`.
- **Cluster**: partitions, account, resources, GPU exclusions in `config/cluster.yaml`.

## Testing

```bash
pip install -e . && pytest        # decorrelation-gate unit tests (synthetic, NumPy only)
```

## Citing and acknowledgements

This workflow is a thin layer over excellent open-source software. If you use it, please cite the
tools you actually relied on. See [CITATION.cff](CITATION.cff) for machine-readable metadata.

**Force field and parametrisation**
- **presto** — bespoke torsion fitting against AIMNet2. Repo: https://github.com/cole-group/presto (v0.9.0).
- **presto-polymer-frag** — side-chain truncation and parameter transfer (Matta Research Group):
  https://github.com/matta-research-group/presto-polymer-frag.
- **OpenFF Toolkit / Interchange / NAGL** — base force field (Sage), system construction, and
  graph-neural-network AM1-BCC ("AshGC") charges (`openff-gnn-am1bcc-1.0.0`):
  https://github.com/openforcefield/openff-toolkit ·
  https://github.com/openforcefield/openff-interchange ·
  https://github.com/openforcefield/openff-nagl ·
  https://github.com/openforcefield/openff-nagl-models.
- **RDKit** — cheminformatics and conformer generation: https://www.rdkit.org.

**Simulation and system building**
- **OpenMM** — MD engine. Eastman, P. *et al.* "OpenMM 8: Molecular Dynamics Simulation with Machine
  Learning Potentials." *J. Phys. Chem. B* **2024**, *128*, 109–116.
  [doi:10.1021/acs.jpcb.3c06662](https://doi.org/10.1021/acs.jpcb.3c06662) · https://openmm.org.
- **packmol** — initial box packing. Martínez, L. *et al.* *J. Comput. Chem.* **2009**, *30*,
  2157–2164. [doi:10.1002/jcc.21224](https://doi.org/10.1002/jcc.21224) · https://m3g.github.io/packmol.

**Analysis**
- **MDAnalysis** — trajectory analysis. Michaud-Agrawal, N. *et al.* *J. Comput. Chem.* **2011**, *32*,
  2319–2327 [doi:10.1002/jcc.21787](https://doi.org/10.1002/jcc.21787); Gowers, R. J. *et al.* *Proc.
  15th Python in Science Conf.* **2016**, 98–105
  [doi:10.25080/Majora-629e541a-00e](https://doi.org/10.25080/Majora-629e541a-00e) · https://www.mdanalysis.org.
- **distopia** — SIMD distance kernels used by MDAnalysis: https://github.com/MDAnalysis/distopia.
- **MDTraj** — trajectory I/O. McGibbon, R. T. *et al.* *Biophys. J.* **2015**, *109*, 1528–1532.
  [doi:10.1016/j.bpj.2015.08.015](https://doi.org/10.1016/j.bpj.2015.08.015) · https://www.mdtraj.org.
- **NetworkX** — aggregate-network analysis. Hagberg, A. A.; Schult, D. A.; Swart, P. J. "Exploring
  Network Structure, Dynamics, and Function using NetworkX." *Proc. 7th Python in Science Conf.
  (SciPy 2008)*, 11–15 · https://networkx.org. 

**Glass transition, clustering, fitting**
- **Tg (UMAP) method** — Turney, H. N.; Matta, M. "Detection of Polymer Glass Transition Temperature
  with Unsupervised Machine Learning and Neural Network Partial Charges." *Macromolecules* **2026**.
  [doi:10.1021/acs.macromol.6c01528](https://doi.org/10.1021/acs.macromol.6c01528) · code:
  https://github.com/matta-research-group/glass_transition_paper.
- **scikit-learn** — Pedregosa, F. *et al.* *J. Mach. Learn. Res.* **2011**, *12*, 2825–2830 ·
  https://scikit-learn.org.
- **umap-learn** — McInnes, L.; Healy, J.; Melville, J. "UMAP: Uniform Manifold Approximation and
  Projection for Dimension Reduction." *arXiv*:1802.03426 (2018); McInnes *et al.* *J. Open Source
  Softw.* **2018**, *3*(29), 861 [doi:10.21105/joss.00861](https://doi.org/10.21105/joss.00861) ·
  https://github.com/lmcinnes/umap.
- **pwlf** — piecewise-linear (dilatometric) Tg fit: https://github.com/cjekel/piecewise_linear_fit_py.

**Numerics, infrastructure, visualisation**
- **NumPy** — Harris, C. R. *et al.* *Nature* **2020**, *585*, 357–362.
  [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).
- **pandas** — https://pandas.pydata.org · **PyYAML** — https://pyyaml.org.
- **Weights & Biases** — experiment tracking: https://wandb.ai.
- **marimo** — reactive notebooks (`notebooks/box_viewer.py`): https://marimo.io.
- **Molecular Nodes** — Blender-based 3D rendering: https://github.com/BradyAJohnston/MolecularNodes.
- **pixi** — environment manager for the presto env: https://pixi.sh.

## License

MIT — see [LICENSE](LICENSE).
