"""Offline aggregation analysis of one molecule x replica (CPU), same code as the live in-runner analysis.

    python -m mdwf.analysis.run --id <ID> --replica 1 --mol-dir <run>/mols/<ID> --out <run>/mols/<ID>/analysis_r1

Reads the production segment's DCD parts (traj_production_part*.dcd, written unwrapped by the runner), drops frames
repeated after a restart (by time), takes one frame every --stride-ps (default 50 ps) and runs FrameAnalyzer.
Writes: series.csv (per-frame scalars: stacking, aggregates, order, end-to-end, and net_* networkx metrics),
rdf_<name>.csv, rdf_summary.json, p2_r.csv, e2e_<kind>.csv, density_T.csv (cooling segment, 10 K bins; no Tg
fit yet: method pending), groups.json, summary.json; and a W&B run (job_type "analysis") with the summary and
the RDF curves (soft-fail).

The networkx aggregate-network analysis (mdwf.analysis.network; largest aggregate, node analysis, 3D
percolation, cross-frame similarity, kugupu-style contact lifetimes) runs per frame unless the analysis yaml
sets network.enabled: false, or networkx is not installed (then it is skipped and the rest still runs). It
adds net_* columns to series.csv, a "network" block to summary.json, and net_jaccard_lag.csv,
net_consecutive.csv, net_occupancy.csv, net_contact_lifetimes.csv, net_contact_survival.csv.

Side-chain segregation (mdwf.analysis.segregation; enabled unless the analysis yaml sets
segregation.enabled: false): the core-vs-side concentration structure factor S_cc(q) -> sq_core_side.csv
plus a "segregation" block in summary.json (lamellar peak q*, spacing d* = 2pi/q*), and, for
glycol-bearing molecules, per-frame glycol-oxygen percolation gl_* columns in series.csv (an
ion-transport-channel connectivity proxy for OECTs). The glycol-O contact cutoff defaults to the
ether-oxygen (OO) RDF first-minimum taken from a PRIOR run's rdf_summary.json (so run the analysis once to
generate the RDF, then re-run); if no RDF is available yet it falls back to segregation.glycol.cutoff_A.
An electron-weighted powder I(q) comparable to a
GIWAXS line cut is written to iq_xray.csv, with the lamellar (100) and pi-pi (010) peak positions and
d-spacings (in the SCE lamellar_spacing / pi_pi_spacing conventions) under summary.json "segregation".giwaxs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("mdwf.analysis")


def density_vs_T(log_csv: Path, segment: str = "cool", bin_K: float = 10.0) -> list[dict]:
    rows = [r for r in csv.DictReader(open(log_csv)) if r["segment"] == segment]
    bins: dict[float, list[float]] = {}
    for r in rows:
        T = float(r["T_target_K"])
        key = round(T / bin_K) * bin_K
        bins.setdefault(key, []).append(float(r["density_g_cm3"]))
    return [{"T_K": k, "density_mean": float(np.mean(v)), "density_sd": float(np.std(v)), "n": len(v)}
            for k, v in sorted(bins.items(), reverse=True)]


def atom_Z(u) -> np.ndarray:
    """Per-atom atomic number (electron count) for the X-ray-weighted I(q). Uses topology elements if
    present, else nearest element by mass. Covers the elements in these molecules (H,C,N,O,F,P,S,Cl,Br)."""
    sym2z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "Br": 35}
    try:
        els = [str(e).strip().capitalize() for e in u.atoms.elements]
        if any(els):
            return np.array([sym2z.get(e, 6) for e in els], dtype=float)
    except Exception:
        pass
    mass2z = {1.0: 1, 12.0: 6, 14.0: 7, 16.0: 8, 19.0: 9, 31.0: 15, 32.1: 16, 35.5: 17, 79.9: 35}
    return np.array([min(mass2z.items(), key=lambda kv: abs(kv[0] - float(m)))[1] for m in u.atoms.masses], dtype=float)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--replica", type=int, default=1)
    ap.add_argument("--mol-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--segment", default="production")
    ap.add_argument("--stride-ps", type=float, default=50.0)
    ap.add_argument("--config", type=Path, default=None, help="analysis yaml (thresholds, cc_rdf_positions)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    import yaml
    import MDAnalysis as mda
    from mdwf.analysis.frame import FrameAnalyzer
    from mdwf.analysis.groups import groups_from_build
    try:                                        # networkx is optional: without it the rest still runs
        from mdwf.analysis import network as net
    except ImportError as exc:
        net = None
        log.warning("network analysis disabled (%s): install networkx to enable it", exc)
    try:                                        # segregation + network share mdwf.analysis.percolation
        from mdwf.analysis import segregation as seg
    except ImportError as exc:
        seg = None
        log.warning("segregation metrics disabled (%s)", exc)

    cfg = yaml.safe_load(args.config.read_text()) if args.config and args.config.exists() else {}
    mol_dir, out = args.mol_dir.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prod = mol_dir / f"production_r{args.replica}"
    meta = yaml.safe_load((mol_dir / "pack" / "box_meta.yaml").read_text())
    n_mol = int(meta["n_molecules"])
    groups = groups_from_build(mol_dir / "build", args.id, cfg.get("cc_rdf_positions"))
    (out / "groups.json").write_text(json.dumps(groups.summary(), indent=2))
    fa = FrameAnalyzer(groups, n_mol, cfg.get("thresholds"))
    ncfg = cfg.get("network", {}) or {}
    do_net = ncfg.get("enabled", True) and net is not None
    network = net.NetworkAnalyzer(n_mol, betweenness=ncfg.get("betweenness", True),
                                  jaccard_max_lag=ncfg.get("jaccard_max_lag_frames", 400),
                                  survival_max_lag=ncfg.get("survival_max_lag_frames", 400)) if do_net else None
    log.info("%s r%d: %d molecules, %d rings in %d groups, chains %s, backend %s, network %s", args.id,
             args.replica, n_mol, fa.n_rings, len(groups.group_labels), groups.chain_kinds, fa.backend,
             "on" if do_net else "off")

    parts = sorted(prod.glob(f"traj_{args.segment}_part*.dcd"), key=lambda p: int(p.stem.rsplit("part", 1)[1]))
    if not parts:
        log.error("no %s trajectory in %s", args.segment, prod)
        return 1
    u = mda.Universe(str(mol_dir / "pack" / "packed.pdb"), [str(p) for p in parts], format="DCD")
    if u.atoms.n_atoms != n_mol * groups.n_atoms:
        log.error("topology atoms %d != %d x %d", u.atoms.n_atoms, n_mol, groups.n_atoms)
        return 1

    # side-chain segregation (offline): S_cc(q), X-ray I(q)/GIWAXS, glycol-O percolation (one analyser).
    scfg = cfg.get("segregation", {}) or {}
    do_seg = scfg.get("enabled", True) and seg is not None
    segment_an = None
    if do_seg:
        # Glycol-O contact cutoff: prefer the ether-oxygen (OO) RDF first-minimum from a PRIOR run's
        # rdf_summary.json (the OO RDF is computed in this run too, but only after the frame loop, so the
        # percolation must read the previous run's value). Assumes the analysis has already been run once to
        # generate the RDF; the first ever run, or any missing/invalid value, falls back to cutoff_A.
        gl_cfg = scfg.get("glycol", {}) or {}
        gl_cutoff = float(gl_cfg.get("cutoff_A", 5.5))
        gl_cutoff_src = "config cutoff_A (no prior RDF)"
        if gl_cfg.get("cutoff_from_rdf", True) and (out / "rdf_summary.json").exists():
            try:
                fm = (json.loads((out / "rdf_summary.json").read_text()).get("OO") or {}).get("first_min_A")
                if isinstance(fm, (int, float)) and fm > 0:
                    gl_cutoff, gl_cutoff_src = float(fm), "OO RDF first-minimum (prior rdf_summary.json)"
            except Exception:
                pass
        sq_cfg = scfg.get("sq", {}) or {}
        segment_an = seg.SegregationAnalyzer(
            groups, n_mol, np.asarray(u.atoms.masses) > 1.1, atom_Z(u),
            sq_cfg=sq_cfg, xray_cfg=scfg.get("xray"),
            gl_cutoff=gl_cutoff, gl_cutoff_src=gl_cutoff_src,
            sq_every=int(sq_cfg.get("every_frames", 5)), sq_max_frames=int(sq_cfg.get("max_frames", 30)))
        log.info("segregation on: S(q) core(%d)-vs-side(%d) heavy atoms/mol, glycol-O percolation %s%s",
                 segment_an.n_core_per_mol, segment_an.n_side_per_mol,
                 "on" if segment_an.has_glycol else "off (no ether O)",
                 f", cutoff {gl_cutoff:.2f} A [{gl_cutoff_src}]" if segment_an.has_glycol else "")

    last_t, next_t, t0, used = -1e30, None, time.time(), 0
    for ts in u.trajectory:
        t = float(ts.time)
        if t <= last_t + 1e-6:          # repeated after a restart
            continue
        last_t = t
        if next_t is None:
            next_t = t
        if t + 1e-6 < next_t:
            continue
        next_t = t + args.stride_ps
        pos, L = u.atoms.positions, float(ts.dimensions[0])
        row = fa.update(pos, L, accumulate=True)
        if network is not None:
            row.update(network.update(fa.last_contacts, t))
        if segment_an is not None:
            row.update(segment_an.update(pos, L))
        fa.series.append({"time_ps": t, **row})
        used += 1
    log.info("analysed %d frames in %.0f s", used, time.time() - t0)
    if not used:
        log.error("no frames analysed")
        return 1

    res = fa.finalize()
    write_csv(out / "series.csv", fa.series)
    rdf_sum = {}
    for name, d in res["rdf"].items():
        safe = name.replace("/", "_").replace("|", "-").replace(":", "").replace("(", "").replace(")", "")
        write_csv(out / f"rdf_{safe}.csv", [{"r_A": r, "g": g} for r, g in zip(d["r_A"], d["g"])])
        rdf_sum[name] = {k: d[k] for k in ("first_peak_A", "first_peak_g", "first_min_A", "coordination_to_first_min")}
    (out / "rdf_summary.json").write_text(json.dumps(rdf_sum, indent=2))
    if res["p2_r"]:
        write_csv(out / "p2_r.csv", [{"r_A": r, "P2": p} for r, p in zip(res["p2_r"]["r_A"], res["p2_r"]["P2"])])
    for k, d in res["e2e"].items():
        write_csv(out / f"e2e_{k}.csv", [{"r_A": r, "p": p} for r, p in zip(d["r_A"], d["p"])])
    dT = density_vs_T(prod / "log.csv") if (prod / "log.csv").exists() else []
    write_csv(out / "density_T.csv", dT)

    keys = [k for k in fa.series[0] if k != "time_ps"]
    means = {k: float(np.nanmean([s[k] for s in fa.series])) for k in keys}
    summary = {"id": args.id, "replica": args.replica, "frames": used, "stride_ps": args.stride_ps,
               "time_ps": [fa.series[0]["time_ps"], fa.series[-1]["time_ps"]], "backend": fa.backend,
               "means": means, "rdf": rdf_sum, "e2e_mean_A": {k: d["mean_A"] for k, d in res["e2e"].items()},
               "density_300K_production_mean": None, "groups": groups.summary()["ring_groups"]}
    lrows = [r for r in csv.DictReader(open(prod / "log.csv")) if r["segment"] == args.segment] if (prod / "log.csv").exists() else []
    if lrows:
        summary["density_300K_production_mean"] = float(np.mean([float(r["density_g_cm3"]) for r in lrows]))

    # aggregate-network analysis: write the cross-frame tables and add the network summary block (per-frame
    # net_* means come from `means`; the similarity / contact-lifetime stats from the analyser).
    net_res = network.result() if network is not None else None
    if net_res is not None:
        for name, rows in net_res["tables"].items():
            write_csv(out / name, rows)
        summary["network"] = {
            "percolation": {
                "frac_frames_percolating": means.get("net_percolating"),
                "frac_frames_percolating_3d": means.get("net_percolating_3d"),
                "mean_perco_dim": means.get("net_perco_dim"),
                "frac_frames_spans_x": means.get("net_spans_x"),
                "frac_frames_spans_y": means.get("net_spans_y"),
                "frac_frames_spans_z": means.get("net_spans_z"),
            },
            "largest_cluster_mean": means.get("net_largest_cluster"),
            **net_res["summary"],
        }

    # side-chain segregation: write the S_cc(q) / X-ray I(q) tables and add the segregation summary block
    seg_res = segment_an.result() if segment_an is not None else None
    if seg_res is not None:
        for name, rows in seg_res["tables"].items():
            write_csv(out / name, rows)
        if seg_res["summary"]:
            summary["segregation"] = seg_res["summary"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("summary: %s", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in means.items()
                             if k.startswith(("S/core", "stack_ff_frac", "agg_largest", "e2e/"))})

    # W&B (soft-fail): summary scalars + RDF curves
    if os.environ.get("WANDB_MODE", "") != "disabled":
        try:
            import wandb
            run = wandb.init(project=os.environ.get("WANDB_PROJECT", "small_molecule_md"), group=args.id, job_type="analysis",
                             id=f"{args.id}_r{args.replica}_analysis", name=f"{args.id}_r{args.replica}_analysis",
                             resume="allow", config={"stride_ps": args.stride_ps, "groups": groups.summary()})
            run.summary.update({f"mean/{k}": v for k, v in means.items()})
            run.summary.update({f"rdf/{n}/{k}": v for n, d in rdf_sum.items() for k, v in d.items()})
            for name, d in res["rdf"].items():
                tab = wandb.Table(data=[[r, g] for r, g in zip(d["r_A"], d["g"])], columns=["r_A", "g"])
                run.log({f"rdf/{name}": wandb.plot.line(tab, "r_A", "g", title=f"{args.id} g(r) {name}")})
            if net_res is not None:
                run.summary.update({f"network/{k}": v for k, v in net_res["summary"]["similarity"].items()})
                run.summary.update({f"network/lifetime/{k}": v for k, v in net_res["summary"]["contact_lifetimes"].items()})
                jl = net_res["tables"]["net_jaccard_lag.csv"]
                jt = wandb.Table(data=[[r["lag_ps"], r["jaccard_mean"]] for r in jl], columns=["lag_ps", "jaccard"])
                run.log({"network/jaccard_vs_lag": wandb.plot.line(jt, "lag_ps", "jaccard",
                                                                   title=f"{args.id} largest-cluster Jaccard vs lag")})
                sv = net_res["tables"]["net_contact_survival.csv"]
                st = wandb.Table(data=[[r["lag_ps"], r["survival"]] for r in sv], columns=["lag_ps", "survival"])
                run.log({"network/contact_survival": wandb.plot.line(st, "lag_ps", "survival",
                                                                     title=f"{args.id} contact survival C(tau)")})
            seg_summary = seg_res["summary"] if seg_res is not None else None
            if seg_summary:
                for k, v in seg_summary.get("glycol_percolation", {}).items():
                    if isinstance(v, (int, float)):
                        run.summary[f"segregation/glycol/{k}"] = v
                sq = seg_summary.get("sq_core_side", {})
                for k in ("q_star_invA", "d_star_A", "S_star", "is_peak"):
                    if sq.get(k) is not None:
                        run.summary[f"segregation/sq/{k}"] = sq[k]
                if (out / "sq_core_side.csv").exists():
                    import csv as _csv
                    rows = list(_csv.DictReader(open(out / "sq_core_side.csv")))
                    tab = wandb.Table(data=[[float(r["q_invA"]), float(r["S_cc"])] for r in rows if r["S_cc"] not in ("", "nan")],
                                      columns=["q_invA", "S_cc"])
                    run.log({"segregation/S_cc_q": wandb.plot.line(tab, "q_invA", "S_cc", title=f"{args.id} S_cc(q) core-vs-side")})
                gi = seg_summary.get("giwaxs", {})
                for k in ("lamellar_spacing_A", "pi_pi_spacing_A"):
                    if gi.get(k) is not None:
                        run.summary[f"segregation/giwaxs/{k}"] = gi[k]
                if (out / "iq_xray.csv").exists():
                    import csv as _csv
                    rows = list(_csv.DictReader(open(out / "iq_xray.csv")))
                    tab = wandb.Table(data=[[float(r["q_invA"]), float(r["I"])] for r in rows if r["I"] not in ("", "nan")],
                                      columns=["q_invA", "I"])
                    run.log({"segregation/I_xray_q": wandb.plot.line(tab, "q_invA", "I", title=f"{args.id} X-ray I(q) (~GIWAXS)")})
            run.finish()
        except Exception as exc:
            log.warning("W&B summary skipped: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
