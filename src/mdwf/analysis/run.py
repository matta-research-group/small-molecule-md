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
ion-transport-channel connectivity proxy for OECTs). An electron-weighted powder I(q) comparable to a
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
    try:                                        # segregation reuses network's periodic union-find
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
    bet = ncfg.get("betweenness", True)
    jac_max_lag = ncfg.get("jaccard_max_lag_frames", 400)
    surv_max_lag = ncfg.get("survival_max_lag_frames", 400)
    tracker = net.LargestClusterTracker(n_mol) if do_net else None
    lifetimes = net.ContactLifetimes() if do_net else None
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

    # side-chain segregation metrics (offline): S_cc(q) core-vs-side contrast + glycol-O percolation.
    scfg = cfg.get("segregation", {}) or {}
    do_seg = scfg.get("enabled", True) and seg is not None
    na = groups.n_atoms
    core_local = sorted(groups.core_atoms)
    side_local = sorted(set(range(na)) - set(groups.core_atoms))
    oo_local = sorted(getattr(groups, "oo_atoms", []) or [])
    molbase = (np.arange(n_mol) * na)[:, None]
    def tile(local):
        return (molbase + np.asarray(local, dtype=np.int64)[None, :]).ravel() if len(local) else np.array([], dtype=np.int64)
    core_g, side_g, oo_g = tile(core_local), tile(side_local), tile(oo_local)
    heavy = np.asarray(u.atoms.masses) > 1.1
    core_hg = core_g[heavy[core_g]] if len(core_g) else core_g
    side_hg = side_g[heavy[side_g]] if len(side_g) else side_g
    sq_cfg = scfg.get("sq", {}) or {}
    sq_acc = seg.SqAccumulator(q_max=float(sq_cfg.get("q_max", 1.0)), dq=float(sq_cfg.get("dq", 0.03))) if do_seg else None
    sq_every = int(sq_cfg.get("every_frames", 5))
    sq_max_frames = int(sq_cfg.get("max_frames", 30))
    xcfg = scfg.get("xray", {}) or {}
    do_xray = do_seg and xcfg.get("enabled", True)
    xray_acc = seg.SqAccumulator(q_max=float(xcfg.get("q_max", 2.2)), dq=float(xcfg.get("dq", 0.02))) if do_xray else None
    all_heavy_g = np.where(heavy)[0]
    Z_heavy = atom_Z(u)[all_heavy_g] if do_xray else None
    gl_cutoff = float((scfg.get("glycol", {}) or {}).get("cutoff_A", 5.5))
    has_glycol = do_seg and len(oo_local) > 0
    if do_seg:
        log.info("segregation on: S(q) core(%d)-vs-side(%d) heavy atoms/mol, glycol-O percolation %s (%d ether-O/mol)",
                 len(core_hg) // max(n_mol, 1), len(side_hg) // max(n_mol, 1),
                 "on" if has_glycol else "off (no ether O)", len(oo_local))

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
        row = fa.update(u.atoms.positions, float(ts.dimensions[0]), accumulate=True)
        if do_net:
            nrow, largest = net.analyze_frame(fa.last_contacts, betweenness=bet)
            G, _ = net.build_graph(fa.last_contacts)
            tracker.add(largest, t)
            lifetimes.update(set(G.edges()), t)
            row = {**row, **{f"net_{k}": v for k, v in nrow.items()}}
        if do_seg:
            if has_glycol:
                row.update(seg.glycol_percolation(u.atoms.positions[oo_g], float(ts.dimensions[0]), gl_cutoff))
            if sq_acc is not None and sq_acc.n_frames < sq_max_frames and used % sq_every == 0:
                L_now = float(ts.dimensions[0])
                sq_acc.add(u.atoms.positions[core_hg], u.atoms.positions[side_hg], L_now)
                if xray_acc is not None:
                    xray_acc.add_weighted(u.atoms.positions[all_heavy_g], Z_heavy, L_now)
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

    # networkx aggregate-network analysis (per-frame net_* columns are already in series.csv): the
    # cross-frame similarity of the largest aggregate and the kugupu-style contact lifetimes.
    net_summary = None
    if do_net:
        write_csv(out / "net_jaccard_lag.csv", tracker.jaccard_vs_lag(max_lag=jac_max_lag))
        write_csv(out / "net_consecutive.csv", tracker.consecutive())
        occ = tracker.occupancy()
        write_csv(out / "net_occupancy.csv", [{"molecule": i, "occupancy": float(occ[i])} for i in range(n_mol)])
        write_csv(out / "net_contact_lifetimes.csv", lifetimes.run_rows())
        write_csv(out / "net_contact_survival.csv", lifetimes.survival(max_lag=surv_max_lag))
        net_summary = {"similarity": tracker.summary(), "contact_lifetimes": lifetimes.summary()}

    keys = [k for k in fa.series[0] if k != "time_ps"]
    means = {k: float(np.nanmean([s[k] for s in fa.series])) for k in keys}
    summary = {"id": args.id, "replica": args.replica, "frames": used, "stride_ps": args.stride_ps,
               "time_ps": [fa.series[0]["time_ps"], fa.series[-1]["time_ps"]], "backend": fa.backend,
               "means": means, "rdf": rdf_sum, "e2e_mean_A": {k: d["mean_A"] for k, d in res["e2e"].items()},
               "density_300K_production_mean": None, "groups": groups.summary()["ring_groups"]}
    lrows = [r for r in csv.DictReader(open(prod / "log.csv")) if r["segment"] == args.segment] if (prod / "log.csv").exists() else []
    if lrows:
        summary["density_300K_production_mean"] = float(np.mean([float(r["density_g_cm3"]) for r in lrows]))
    if net_summary is not None:
        # percolation / node means come from the net_* columns already in `means`; add the cross-frame bits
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
            "similarity": net_summary["similarity"],
            "contact_lifetimes": net_summary["contact_lifetimes"],
        }
    # side-chain segregation summary: S_cc(q) lamellar peak + glycol-O percolation means
    seg_summary = None
    if do_seg:
        seg_summary = {}
        if sq_acc is not None and sq_acc.n_frames:
            r = sq_acc.result()
            write_csv(out / "sq_core_side.csv",
                      [{"q_invA": float(q), "S_cc": float(s)} for q, s in zip(r["q_invA"], r["S_cc"])])
            seg_summary["sq_core_side"] = {"frames": r["n_frames"], **seg.segregation_peak(r["q_invA"], r["S_cc"])}
        if xray_acc is not None and xray_acc.n_frames:
            rx = xray_acc.result()                          # electron-weighted powder I(q) ~ GIWAXS line cut
            write_csv(out / "iq_xray.csv",
                      [{"q_invA": float(q), "I": float(s)} for q, s in zip(rx["q_invA"], rx["S_cc"])])
            seg_summary["giwaxs"] = {"frames": rx["n_frames"], **seg.giwaxs_peaks(rx["q_invA"], rx["S_cc"])}
        if has_glycol:
            seg_summary["glycol_percolation"] = {
                "frac_frames_percolating": means.get("gl_percolating"),
                "frac_frames_percolating_3d": means.get("gl_percolating_3d"),
                "mean_perco_dim": means.get("gl_perco_dim"),
                "largest_o_cluster_frac_mean": means.get("gl_largest_o_cluster_frac"),
                "frac_o_in_spanning_mean": means.get("gl_frac_o_in_spanning"),
                "cutoff_A": gl_cutoff,
            }
        summary["segregation"] = seg_summary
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
            if net_summary is not None:
                run.summary.update({f"network/{k}": v for k, v in net_summary["similarity"].items()})
                run.summary.update({f"network/lifetime/{k}": v for k, v in net_summary["contact_lifetimes"].items()})
                jl = tracker.jaccard_vs_lag(max_lag=jac_max_lag)
                jt = wandb.Table(data=[[r["lag_ps"], r["jaccard_mean"]] for r in jl], columns=["lag_ps", "jaccard"])
                run.log({"network/jaccard_vs_lag": wandb.plot.line(jt, "lag_ps", "jaccard",
                                                                   title=f"{args.id} largest-cluster Jaccard vs lag")})
                sv = lifetimes.survival(max_lag=surv_max_lag)
                st = wandb.Table(data=[[r["lag_ps"], r["survival"]] for r in sv], columns=["lag_ps", "survival"])
                run.log({"network/contact_survival": wandb.plot.line(st, "lag_ps", "survival",
                                                                     title=f"{args.id} contact survival C(tau)")})
            if seg_summary is not None:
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
