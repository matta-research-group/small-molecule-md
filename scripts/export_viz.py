"""Export thinned trajectories + atom groups of one or more molecules for local visualisation (notebooks/box_viewer.py).

Run on CREATE in the MD env (needs mdwf.analysis.groups, i.e. RDKit + presto_polymer_frag):

    python scripts/export_viz.py --run-root runs/<batch> --ids <MOL_A> <MOL_B> --out viz_export --frames 200

For every molecule and segment that has a trajectory, writes <out>/<ID>/:
  top.pdb                      packed.pdb (topology with CONECT bonds; coordinates of the packed box)
  <stage>__<segment>.dcd       N evenly spaced frames (restart repeats dropped); molecules (already whole in the runner's DCDs) have their centres of mass wrapped into the box (MDAnalysis wrap, compound=fragments), so the box looks
                               filled; positions inside each molecule are untouched
  <stage>__<segment>.csv       per exported frame: segment time (ns), T target and instantaneous T, density (from the
                               nearest log.csv row)
  groups.json                  per-molecule atom indices (local, 0-based): core atoms, every core ring with its ring
                               group label, side chains (kind, atoms, ether O), plus n_molecules / n_atoms_per_molecule
                               and the analysis thresholds (config/analysis.yaml) used for pi-stacking
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SEGMENTS = [("anneal", "compress"), ("anneal", "melt"), ("production_r1", "cool"), ("production_r1", "equilibrate"),
            ("production_r1", "production")]


def export_groups(mol_dir: Path, mol_id: str, out: Path) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from mdwf.analysis.groups import groups_from_build
    meta = yaml.safe_load((mol_dir / "pack" / "box_meta.yaml").read_text())
    g = groups_from_build(mol_dir / "build", mol_id)
    cfg = yaml.safe_load((ROOT / "config" / "analysis.yaml").read_text()) or {}
    d = {"id": mol_id, "n_molecules": int(meta["n_molecules"]), "n_atoms_per_molecule": int(meta["n_atoms_per_molecule"]),
         "core_atoms": [int(i) for i in g.core_atoms],
         "rings": [[int(i) for i in r] for r in g.rings], "ring_group": [int(i) for i in g.ring_group],
         "ring_group_labels": list(g.group_labels),
         "chains": [{"kind": c.kind, "atoms": [int(i) for i in c.atoms], "ether_o": [int(i) for i in c.ether_o],
                     "root": int(c.root), "first": int(c.first), "last": int(c.last)} for c in g.chains],
         "thresholds": cfg.get("thresholds", {})}
    (out / "groups.json").write_text(json.dumps(d, indent=1))
    return d


def export_segment(mol_dir: Path, stage: str, segment: str, out: Path, n_frames: int) -> dict | None:
    import MDAnalysis as mda
    from MDAnalysis import transformations as trans
    parts = sorted((mol_dir / stage).glob(f"traj_{segment}_part*.dcd"), key=lambda p: int(p.stem.rsplit("part", 1)[1]))
    if not parts:
        return None
    top = str(mol_dir / "pack" / "packed.pdb")
    u = mda.Universe(top, [str(p) for p in parts], format="DCD")
    # frame times; drop frames repeated after a restart (keep the first occurrence of each time); a running job
    # may have a partial last frame, which is skipped
    times, keep, last = [], [], -1e30
    try:
        for ts in u.trajectory:
            t = float(ts.time)
            if t > last + 1e-6:
                keep.append(ts.frame)
                times.append(t)
                last = t
    except Exception as exc:
        print(f"  {segment}: stopped reading at frame {len(keep)}: {exc}", file=sys.stderr)
    if not keep:
        return None
    pick = np.unique(np.linspace(0, len(keep) - 1, min(n_frames, len(keep))).round().astype(int))
    frames = [keep[i] for i in pick]
    t0 = times[0] - float(u.trajectory.dt)
    ag = u.atoms
    u.trajectory.add_transformations(trans.wrap(ag, compound="fragments"))   # molecules are already whole (unwrapped DCD)
    name = f"{stage}__{segment}"
    with mda.Writer(str(out / f"{name}.dcd"), ag.n_atoms) as w:
        for f in frames:
            u.trajectory[f]
            w.write(ag)
    # per-frame state from log.csv (segment time in ps)
    seg_t = np.array([(times[i] - t0) / 1000.0 for i in pick])
    rows = pd.DataFrame({"frame": np.arange(len(pick)), "time_ns": seg_t})
    log = mol_dir / stage / "log.csv"
    if log.exists():
        lg = pd.read_csv(log)
        lg = lg[lg["segment"] == segment].drop_duplicates("step", keep="last").sort_values("time_ps")
        if len(lg):
            idx = np.searchsorted(lg["time_ps"].to_numpy(), seg_t * 1000.0).clip(0, len(lg) - 1)
            for c in ("T_target_K", "T_K", "density_g_cm3"):
                rows[c] = lg[c].to_numpy()[idx]
    rows.to_csv(out / f"{name}.csv", index=False)
    return {"segment": name, "frames": int(len(pick)), "of": int(len(keep)), "t_ns": [float(seg_t[0]), float(seg_t[-1])]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", action="append", required=True, type=Path)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=200, help="frames per segment, evenly spaced")
    ap.add_argument("--segments", nargs="*", default=None, help="stage:segment pairs (default: all with trajectories)")
    args = ap.parse_args(argv)
    segs = [tuple(s.split(":")) for s in args.segments] if args.segments else SEGMENTS
    for mid in args.ids:
        mol_dir = next((rr / "mols" / mid for rr in args.run_root if (rr / "mols" / mid).is_dir()), None)
        if mol_dir is None:
            print(f"{mid}: not found", file=sys.stderr)
            continue
        out = args.out / mid
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(mol_dir / "pack" / "packed.pdb", out / "top.pdb")
        export_groups(mol_dir, mid, out)
        info = {"id": mid, "run_root": str(mol_dir.parent.parent), "segments": []}
        for stage, segment in segs:
            r = export_segment(mol_dir, stage, segment, out, args.frames)
            if r:
                info["segments"].append(r)
                print(f"{mid} {r['segment']}: {r['frames']} of {r['of']} frames, {r['t_ns'][0]:.2f}-{r['t_ns'][1]:.2f} ns", flush=True)
        (out / "export.json").write_text(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
