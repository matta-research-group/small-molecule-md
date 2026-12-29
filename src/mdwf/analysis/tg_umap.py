"""Glass transition temperature per molecule from the cooling trajectory: UMAP + clustering (Turney & Matta method).

    python -m mdwf.analysis.tg_umap --id <ID> --replica 1 --mol-dir <run>/mols/<ID> --out <...>/analysis_r1

Method (Turney and Matta, Macromolecules, doi:10.1021/acs.macromol.6c01528; implemented from the group's method summary
of the paper and its repository, with the fixes that summary lists):
  1. One frame per temperature from the cooling segment (frames are labelled by the numeric target temperature of
     their MD step, taken from log.csv; never by file name). The runner saves a cooling frame every 100 ps = 0.5 K at
     5 K/ns. If several frames share a temperature, the first is used.
  2. Per molecule ("chain" in the paper): all pairwise distances between its heavy atoms (periodic box,
     MDAnalysis self_distance_array with the distopia backend), frames stacked in temperature order.
  3. Standardise each distance to zero mean and unit variance; UMAP to 2D (random_state=42, n_neighbors=15,
     min_dist=0.1, euclidean).
  4. Ward agglomerative clustering for 2..10 clusters; keep the count with the highest silhouette score.
  5. Grid the UMAP plane; the cluster owning the fullest cell is glassy, all others rubbery. Primary: 10-unit cells
     (as the published outputs); also reported: a 10x10 grid over the embedding range.
  6. Scan upward from the lowest temperature; Tg = temperature of the first state change that starts at least
     10 consecutive rubbery points.
  7. Average over molecules; molecules without a Tg are recorded, not dropped.
Cross-check: two-segment pwlf fit of density vs temperature from the cooling log (breakpoint = density Tg).

Caveats (record with the result): our cooling is continuous at 5 K/ns (the paper holds 1 ns per 0.5 K step, average
0.33 K/ns), and the method was validated on polymer chains; for small molecules it reads intramolecular
conformational change. Use for relative comparison across systems with fixed settings.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("mdwf.tg_umap")
UMAP_SETTINGS = {"random_state": 42, "n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean"}


def glassy_cluster(emb: np.ndarray, labels: np.ndarray, mode: str) -> int:
    if mode == "unit10":
        cells = np.floor(emb / 10.0).astype(int)
    else:   # "grid10x10": 10 equal bins per axis over the embedding range
        lo, hi = emb.min(axis=0), emb.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        cells = np.minimum((10 * (emb - lo) / span).astype(int), 9)
    keys, inv, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    fullest = int(np.argmax(counts))
    members = labels[inv.ravel() == fullest]
    vals, cnt = np.unique(members, return_counts=True)
    return int(vals[np.argmax(cnt)])


def tg_from_states(T_sorted: np.ndarray, rubbery: np.ndarray, run: int = 10) -> float | None:
    """T ascending; Tg = T of the first glassy->rubbery change that starts >= run consecutive rubbery points."""
    for i in range(1, len(T_sorted)):
        if rubbery[i] and not rubbery[i - 1] and i + run <= len(rubbery) and rubbery[i:i + run].all():
            return float(T_sorted[i])
    return None


def analyse_molecule(D: np.ndarray, T: np.ndarray) -> dict:
    import umap
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    sd = D.std(axis=0)
    X = (D - D.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    emb = umap.UMAP(n_components=2, **UMAP_SETTINGS).fit_transform(X)
    best = (None, -2.0, None)
    for k in range(2, 11):
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(emb)
        s = silhouette_score(emb, lab)
        if s > best[1]:
            best = (k, s, lab)
    k, sil, lab = best
    res = {"n_clusters": k, "silhouette": float(sil)}
    for mode in ("unit10", "grid10x10"):
        g = glassy_cluster(emb, lab, mode)
        res[f"Tg_{mode}"] = tg_from_states(T, lab != g)
    return res, emb, lab


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--replica", type=int, default=1)
    ap.add_argument("--mol-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--segment", default="cool")
    ap.add_argument("--prod-dir", type=Path, default=None, help="default <mol-dir>/production_r<replica>")
    ap.add_argument("--protocol", type=Path, default=None,
                    help="production protocol (timestep); default <run>/batch/inputs/protocols/production.yaml")
    ap.add_argument("--max-molecules", type=int, default=None, help="testing only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    import yaml
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import HAS_DISTOPIA, self_distance_array
    from mdwf.chem import from_mapped_smiles
    from importlib.metadata import version as pkg_version
    if not HAS_DISTOPIA:
        log.error("distopia not available")
        return 1

    mol_dir, out = args.mol_dir.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prod = (args.prod_dir or mol_dir / f"production_r{args.replica}").resolve()
    proto_path = args.protocol or (mol_dir.parent.parent / "batch" / "inputs" / "protocols" / "production.yaml")
    proto = yaml.safe_load(proto_path.read_text())
    dt_ps = float(proto.get("timestep_fs", 1.0)) * 1e-3
    proto_segs = {s["name"]: s for s in proto.get("segments", [])}
    T_prod = float(proto_segs.get("production", {}).get("T_K", 300.0))
    cool_rate = proto_segs.get(args.segment, {}).get("rate_K_per_ns")
    meta = yaml.safe_load((mol_dir / "pack" / "box_meta.yaml").read_text())
    n_mol, n_per = int(meta["n_molecules"]), int(meta["n_atoms_per_molecule"])
    info = json.loads((mol_dir / "build" / f"{args.id}.json").read_text())
    rd = from_mapped_smiles(info["mapped_smiles"])
    heavy = np.array([a.GetIdx() for a in rd.GetAtoms() if a.GetAtomicNum() > 1])
    n_pairs = len(heavy) * (len(heavy) - 1) // 2

    # target temperature of every logged step of the segment (the frame label; never a file name)
    step_T = {int(r["step"]): float(r["T_target_K"]) for r in csv.DictReader(open(prod / "log.csv"))
              if r["segment"] == args.segment}
    parts = sorted(prod.glob(f"traj_{args.segment}_part*.dcd"), key=lambda p: int(p.stem.rsplit("part", 1)[1]))
    if not parts or not step_T:
        log.error("no %s trajectory or log rows in %s", args.segment, prod)
        return 1
    u = mda.Universe(str(mol_dir / "pack" / "packed.pdb"), [str(p) for p in parts], format="DCD")

    # one frame per temperature (first frame at that T), heavy-atom positions only
    frames: dict[float, tuple[np.ndarray, float]] = {}
    last_t, unmatched = -1e30, 0
    for ts in u.trajectory:
        t = float(ts.time)
        if t <= last_t + 1e-6:              # repeated after a restart
            continue
        last_t = t
        step = int(round(t / dt_ps))        # the runner stamps DCD frames with their MD step (time = step x dt)
        T = step_T.get(step)
        if T is None:
            unmatched += 1
            continue
        T = round(T, 3)
        if T in frames:
            continue
        frames[T] = (u.atoms.positions.reshape(n_mol, n_per, 3)[:, heavy, :].astype(np.float32).copy(),
                     float(ts.dimensions[0]))
    T_sorted = np.array(sorted(frames))     # ascending, numeric
    n_fr = len(T_sorted)
    log.info("%s: %d cooling frames (one per temperature, %.1f-%.1f K), %d frames without a logged step; "
             "%d heavy atoms -> %d distances per frame", args.id, n_fr, T_sorted.min(), T_sorted.max(), unmatched,
             len(heavy), n_pairs)
    if n_fr < 30:
        log.error("too few cooling frames (%d) for UMAP", n_fr)
        return 1

    mols = range(min(n_mol, args.max_molecules or n_mol))
    D = np.empty((n_fr, n_pairs), dtype=np.float64)     # preallocated, reused per molecule
    rows, embs, t0 = [], {}, time.time()
    for m in mols:
        for f, T in enumerate(T_sorted):
            xyz, L = frames[T]
            box = np.array([L, L, L, 90, 90, 90], dtype=np.float32)
            D[f] = self_distance_array(xyz[m], box=box, backend="distopia")
        try:
            res, emb, lab = analyse_molecule(D, T_sorted)
        except Exception as exc:
            res, emb, lab = {"error": str(exc)[:200]}, None, None
        rows.append({"molecule": m, **res})
        if emb is not None:
            embs[f"emb_{m}"] = emb
            embs[f"lab_{m}"] = lab
        if m == 0:
            log.info("molecule 0: %s (%.0f s)", res, time.time() - t0)
    np.savez_compressed(out / "tg_umap_embeddings.npz", T=T_sorted, **embs)
    fields = ["molecule", "n_clusters", "silhouette", "Tg_unit10", "Tg_grid10x10", "error"]
    with open(out / "tg_umap.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})

    def stats(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return {"mean_K": float(np.mean(v)) if v else None, "sd_K": float(np.std(v)) if v else None,
                "n_with_Tg": len(v), "n_without_Tg": len(rows) - len(v),
                "molecules_without_Tg": [r["molecule"] for r in rows if r.get(key) is None]}

    # density cross-check: two-segment pwlf fit of density vs T over the cooling log
    pw = {}
    try:
        import pwlf
        lr = [r for r in csv.DictReader(open(prod / "log.csv")) if r["segment"] == args.segment]
        Tl = np.array([float(r["T_target_K"]) for r in lr])
        rho = np.array([float(r["density_g_cm3"]) for r in lr])
        model = pwlf.PiecewiseLinFit(Tl, rho)
        bp = model.fit(2)
        pw = {"Tg_density_pwlf_K": float(bp[1]), "slopes": [float(x) for x in model.slopes]}
    except Exception as exc:
        pw = {"error": str(exc)[:200]}

    # where each system vitrifies on this cooling, and how far the production state sits below its own Tg,
    # so a 300 K state can be reported relative to each molecule's glass transition rather than in absolute K.
    tg_u, tg_g = stats("Tg_unit10"), stats("Tg_grid10x10")
    tg_dens = pw.get("Tg_density_pwlf_K")
    _num = lambda x: x if isinstance(x, (int, float)) else None
    _margin = lambda tg: round(tg - T_prod, 1) if isinstance(tg, (int, float)) else None
    vitrification = {"production_T_K": T_prod, "cooling_rate_K_per_ns": _num(cool_rate),
                     "Tg_umap_unit10_mean_K": round(tg_u["mean_K"], 1) if tg_u.get("mean_K") is not None else None,
                     "Tg_umap_unit10_sd_K": round(tg_u["sd_K"], 1) if tg_u.get("sd_K") is not None else None,
                     "Tg_density_pwlf_K": round(tg_dens, 1) if isinstance(tg_dens, (int, float)) else None,
                     "margin_below_Tg_umap_K": _margin(tg_u.get("mean_K")),
                     "margin_below_Tg_density_K": _margin(tg_dens)}

    summary = {"id": args.id, "replica": args.replica, "method": "UMAP + Ward clustering per molecule "
               "(Turney & Matta, doi:10.1021/acs.macromol.6c01528)", "umap": UMAP_SETTINGS,
               "frames": n_fr, "T_range_K": [float(T_sorted.min()), float(T_sorted.max())],
               "molecules": len(rows), "Tg_unit10": tg_u, "Tg_grid10x10": tg_g,
               "density_crosscheck": pw, "vitrification": vitrification, "wall_s": round(time.time() - t0, 1),
               "versions": {p: pkg_version(p) for p in ("umap-learn", "scikit-learn", "MDAnalysis")},
               "caveats": ["continuous cooling at the protocol rate (paper: 1 ns holds per 0.5 K, ~0.33 K/ns)",
                           "method validated on polymer chains; here per small molecule (intramolecular change)"]}
    (out / "tg_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Tg (10-unit cells): %s | Tg (10x10 grid): %s | density pwlf: %s | vitrification: %s",
             summary["Tg_unit10"], {k: summary["Tg_grid10x10"][k] for k in ("mean_K", "sd_K", "n_with_Tg")},
             pw, vitrification)
    return 0


if __name__ == "__main__":
    sys.exit(main())
