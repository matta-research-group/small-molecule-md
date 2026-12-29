"""Molecular-network aggregate analysis over an exported production trajectory (top.pdb + DCD).

Builds, per frame, the molecule graph of face-to-face pi-stacking contacts (the same edge as
mdwf.analysis.frame.agg_largest) and runs mdwf.analysis.network: largest aggregate, node analysis,
3D percolation (periodic image tracking), and cross-frame similarity of the largest aggregate.

    python scripts/analyze_network.py --traj trajectories/production/<MOL_ID> --out results/network/<MOL_ID>

Writes under --out: network_series.csv (per-frame), jaccard_lag.csv, consecutive.csv,
occupancy.csv (per molecule), network_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# make src/ importable when run from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def groups_from_json(gj: dict) -> SimpleNamespace:
    """Reconstruct the minimal groups object FrameAnalyzer needs from an exported groups.json
    (no rdkit/build dependency). RDF selections are left empty: network analysis uses only the
    pi-stacking path, run with accumulate=False."""
    chains = [SimpleNamespace(kind=c["kind"], first=c["first"], last=c["last"],
                              atoms=c.get("atoms", []), root=c.get("root"),
                              ether_o=c.get("ether_o", []), cc_atoms=c.get("cc_atoms", []))
              for c in gj["chains"]]
    return SimpleNamespace(
        n_atoms=gj["n_atoms_per_molecule"], core_atoms=gj["core_atoms"],
        rings=gj["rings"], ring_group=gj["ring_group"], group_labels=gj["ring_group_labels"],
        chains=chains, oo_atoms=[], cc_atoms=[],
        chain_kinds=sorted({c["kind"] for c in gj["chains"]}),
    )


def frame_times_ps(traj_dir: Path, n_frames: int) -> np.ndarray:
    """Evenly-spaced frame times (ps) from export.json's t_ns range; falls back to frame index."""
    ej = traj_dir / "export.json"
    if ej.exists():
        seg = json.loads(ej.read_text())["segments"][0]
        t0, t1 = seg["t_ns"]
        return np.linspace(t0, t1, n_frames) * 1000.0
    return np.arange(n_frames, dtype=float)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True, type=Path, help="dir with top.pdb, *.dcd, groups.json, export.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--no-betweenness", action="store_true", help="skip betweenness (faster)")
    args = ap.parse_args(argv)

    import MDAnalysis as mda
    from mdwf.analysis.frame import FrameAnalyzer
    from mdwf.analysis import network as net

    traj = args.traj.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    gj = json.loads((traj / "groups.json").read_text())
    n_mol = int(gj["n_molecules"])
    groups = groups_from_json(gj)
    top = traj / "top.pdb"
    dcds = sorted(traj.glob("*.dcd"))
    if not dcds:
        print("no DCD in", traj, file=sys.stderr)
        return 1
    u = mda.Universe(str(top), [str(d) for d in dcds])
    n_frames = len(u.trajectory)
    if u.atoms.n_atoms != n_mol * groups.n_atoms:
        print(f"atom mismatch {u.atoms.n_atoms} != {n_mol} x {groups.n_atoms}", file=sys.stderr)
        return 1

    fa = FrameAnalyzer(groups, n_mol, gj.get("thresholds"), allow_serial=True)
    tracker = net.LargestClusterTracker(n_mol)
    lifetimes = net.ContactLifetimes()
    times = frame_times_ps(traj, n_frames)

    series: list[dict] = []
    aps_per_frame: list[dict] = []
    snaps: list[dict] = []
    for k, ts in enumerate(u.trajectory):
        L = float(ts.dimensions[0])
        scal = fa.update(u.atoms.positions, L, accumulate=False)   # stacking + stashes last_contacts
        G, info = net.build_graph(fa.last_contacts)
        row, largest = net.analyze_frame(fa.last_contacts, betweenness=not args.no_betweenness)
        tracker.add(largest, times[k])
        lifetimes.update(set(G.edges()), times[k])
        # cross-check: frame.py's own union-find largest must equal the networkx largest
        assert row["largest_cluster"] == scal["agg_largest"], (row["largest_cluster"], scal["agg_largest"])
        series.append({"frame": k, "time_ps": float(times[k]),
                       "box_L_A": L, "stack_ff_pairs": scal["stack_ff_pairs"], **row})
        aps = net.node_metrics(G, largest, betweenness=False).get("articulation_pts_largest", [])
        aps_per_frame.append({"frame": k, "time_ps": float(times[k]), "articulation_pts": json.dumps(aps)})
        # keep a lightweight per-frame snapshot (edges, node xy projection) for a graph drawing later
        snaps.append({"frame": k, "largest": row["largest_cluster"],
                      "edges": [[int(a), int(b), int(d["weight"])] for a, b, d in G.edges(data=True)],
                      "xy": fa.last_contacts["core_centres"][:, :2].round(2).tolist(),
                      "L": L, "members": sorted(int(x) for x in largest)})

    write_csv(out / "network_series.csv", series)
    write_csv(out / "jaccard_lag.csv", tracker.jaccard_vs_lag())
    write_csv(out / "consecutive.csv", tracker.consecutive())
    write_csv(out / "articulation_points.csv", aps_per_frame)
    write_csv(out / "contact_lifetimes.csv", lifetimes.run_rows())
    write_csv(out / "contact_survival.csv", lifetimes.survival())
    occ = tracker.occupancy()
    write_csv(out / "occupancy.csv", [{"molecule": i, "occupancy": float(occ[i])} for i in range(n_mol)])
    # representative frame for a graph drawing = the one whose largest cluster is nearest the median
    med = float(np.median([s["largest"] for s in snaps]))
    rep = min(snaps, key=lambda s: abs(s["largest"] - med))
    rep["occupancy"] = [float(x) for x in occ]
    (out / "graph_snapshot.json").write_text(json.dumps(rep))

    keys = [k for k in series[0] if k not in ("frame", "time_ps")]
    means = {k: float(np.nanmean([s[k] for s in series])) for k in keys}
    summary = {
        "id": traj.name, "n_mol": n_mol, "n_frames": n_frames,
        "time_ps": [float(times[0]), float(times[-1])],
        "means": means,
        "percolation": {
            "frac_frames_percolating": float(np.mean([s["percolating"] for s in series])),
            "frac_frames_percolating_3d": float(np.mean([s["percolating_3d"] for s in series])),
            "frac_frames_spans_x": float(np.mean([s["spans_x"] for s in series])),
            "frac_frames_spans_y": float(np.mean([s["spans_y"] for s in series])),
            "frac_frames_spans_z": float(np.mean([s["spans_z"] for s in series])),
            "mean_perco_dim": float(np.mean([s["perco_dim"] for s in series])),
        },
        "similarity": tracker.summary(),
        "contact_lifetimes": lifetimes.summary(),
    }
    (out / "network_summary.json").write_text(json.dumps(summary, indent=2))
    lt = summary["contact_lifetimes"]
    print(f"{traj.name}: {n_frames} frames, largest={means['largest_cluster']:.1f}/{n_mol}, "
          f"perco_dim_mean={summary['percolation']['mean_perco_dim']:.2f}, "
          f"frac_3D={summary['percolation']['frac_frames_percolating_3d']:.2f}, "
          f"consec_jaccard={summary['similarity']['mean_consecutive_jaccard']:.2f}, "
          f"mean_contact_life={lt.get('mean_lifetime_ps', float('nan')):.0f}ps "
          f"({lt.get('frac_censored', float('nan')):.2f} censored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
