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
            run.finish()
        except Exception as exc:
            log.warning("W&B summary skipped: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
