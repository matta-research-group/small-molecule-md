"""Resumable OpenMM runner for a protocol YAML (anneal or production).

    python -m mdwf.md.runner --stage anneal --id <ID> --build-dir ... --pack-dir ... --protocol anneal.yaml --out <dir>
    python -m mdwf.md.runner --stage production --id <ID> --replica r --start-state <snapshot.xml> ... --out <dir>

Engine: system.xml from `pack` + MonteCarloBarostat + E/Z flat-bottom restraints on every copy (restraints.json),
LangevinMiddle 1 fs, no constraints, CUDA mixed (no silent CPU fallback).

Segments (protocol YAML): `minimise`; NVT/NPT with constant T or a linear T ramp (length_ns or rate_K_per_ns,
piecewise-constant updates every T_update_ps); equilibration segments with min_ns/window_ns/extend_ns/max_ns and the
density drift test (|mean 2nd half - mean 1st half| / mean of the trailing window < max_drift_percent).

Restart: state.xml (portable across GPU types / OpenMM builds) + state.chk + progress.json every checkpoint_every_min
and at every segment end. On restart: resume at the saved step, rewrite log.csv without rows past it, start a new
trajectory part (traj_<segment>_part<k>.dcd; frames are stitched by step later, duplicates dropped).
SIGUSR1 (Slurm, before the wall limit): checkpoint and exit 75 (the sbatch script resubmits).

Exit codes: 0 protocol done (+ final checks passed); 75 checkpointed, needs more time; 3 an equilibration segment
did not converge by max_ns (FAILED with the reason; raise max_ns in the protocol and resume to continue);
1 any other failure (NaN, final checks).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("mdwf.runner")
AMU_G = 1.66053906660e-24
EXIT_RESUBMIT, EXIT_NOT_CONVERGED = 75, 3
CSV_FIELDS = ["step", "time_ps", "segment", "T_target_K", "T_K", "P_target_bar", "PE_kj_mol", "KE_kj_mol",
              "restraint_kj_mol", "volume_nm3", "density_g_cm3", "ns_per_day"]
_STOP = {"usr1": False}


def _on_usr1(signum, frame):
    _STOP["usr1"] = True


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


class Events:
    def __init__(self, path: Path, mol: str, stage: str):
        self.path, self.mol, self.stage = path, mol, stage

    def __call__(self, level: str, msg: str, **values):
        getattr(log, level.lower() if level != "WARN" else "warning")(msg + (f" {values}" if values else ""))
        with open(self.path, "a") as fh:
            fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "level": level,
                                 "mol": self.mol, "stage": self.stage, "msg": msg, "values": values},
                                default=str) + "\n")


class WandbSoft:
    """W&B scalars only; any error disables it for the rest of the run (never stops the MD)."""

    def __init__(self, config: dict):
        self.run = None
        if os.environ.get("WANDB_MODE", "") == "disabled":
            return
        try:
            import wandb
            self.run = wandb.init(config=config, resume="allow", settings=wandb.Settings(silent=True))
        except Exception as exc:   # soft-fail by design
            log.warning("W&B disabled: %s", exc)
            self.run = None

    def log(self, data: dict, step: int):
        if self.run is None:
            return
        try:
            self.run.log(data, step=step)
        except Exception as exc:
            log.warning("W&B disabled after error: %s", exc)
            self.run = None

    def log_curves(self, curves: dict, step: int, prefix: str):
        """curves: name -> (x list, y list, x label, y label); logged as W&B line plots."""
        if self.run is None:
            return
        try:
            import wandb
            data = {}
            for name, (x, y, xl, yl) in curves.items():
                tab = wandb.Table(data=[[a, b] for a, b in zip(x, y) if b is not None], columns=[xl, yl])
                data[f"{prefix}/{name}"] = wandb.plot.line(tab, xl, yl, title=name)
            self.run.log(data, step=step)
        except Exception as exc:
            log.warning("W&B curve logging failed (continuing): %s", exc)

    def alert(self, title: str, text: str):
        if self.run is None:
            return
        try:
            self.run.alert(title=title, text=text)
        except Exception:
            pass

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:
                pass


def drift_test(rows: list[dict], window_ns: float, dt_ps: float) -> dict:
    """Density drift between the two halves of the trailing window (rows of the current segment)."""
    if not rows:
        return {"ok": False, "reason": "no data"}
    t_end = rows[-1]["time_ps"]
    w = [r["density_g_cm3"] for r in rows if r["time_ps"] > t_end - window_ns * 1000.0]
    if len(w) < 10:
        return {"ok": False, "reason": f"only {len(w)} samples in window"}
    half = len(w) // 2
    m1, m2, m = float(np.mean(w[:half])), float(np.mean(w[half:])), float(np.mean(w))
    return {"drift_percent": abs(m2 - m1) / m * 100.0, "rsd_percent": float(np.std(w) / m * 100.0),
            "mean_density": m, "samples": len(w)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["anneal", "production"])
    ap.add_argument("--id", required=True)
    ap.add_argument("--replica", type=int, default=1)
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--pack-dir", required=True, type=Path)
    ap.add_argument("--start-state", type=Path, help="production: anneal snapshot XML")
    ap.add_argument("--protocol", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--precision", default="mixed")
    ap.add_argument("--n-snapshots", type=int, default=None, help="override the protocol's snapshot pool size")
    ap.add_argument("--csv-log", type=Path, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    signal.signal(signal.SIGUSR1, _on_usr1)

    import yaml
    import openmm
    from openmm import app, unit as u
    from mdwf.restraints import RESTRAINT_FORCE_GROUP, add_ez_restraints, deviations_deg, load_restraints

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    proto = yaml.safe_load(args.protocol.read_text())
    ev = Events(out / "events.jsonl", args.id, args.stage)
    csv_path = args.csv_log or (out / "log.csv")
    prog_path = out / "progress.json"
    dt_fs = float(proto.get("timestep_fs", 1.0))
    steps_per_ps = int(round(1000.0 / dt_fs))
    report_steps = int(round(float(proto.get("report_every_ps", 1.0)) * steps_per_ps))
    traj_default_ps = float(proto.get("trajectory_every_ps", 100.0))
    wandb_steps = max(report_steps, int(round(float(proto.get("wandb_every_ps", 10.0)) * steps_per_ps)))
    max_drift = float(proto.get("convergence", {}).get("max_drift_percent", 0.5))
    seed = int(proto.get("seed", 2026)) + (args.replica if args.stage == "production" else 0)

    # ---------------------------------------------------------------- system
    system = openmm.XmlSerializer.deserialize((args.pack_dir / "system.xml").read_text())
    pdb = app.PDBFile(str(args.pack_dir / "packed.pdb"))
    meta = yaml.safe_load((args.pack_dir / "box_meta.yaml").read_text())
    n_mol, n_per = int(meta["n_molecules"]), int(meta["n_atoms_per_molecule"])
    if system.getNumParticles() != n_mol * n_per or pdb.topology.getNumAtoms() != n_mol * n_per:
        raise RuntimeError("system.xml / packed.pdb atom counts do not match box_meta.yaml")
    total_mass_amu = sum(system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles()))
    restraints = load_restraints(args.build_dir / "restraints.json")
    rst = proto.get("restraint", {})
    add_ez_restraints(system, restraints, n_atoms_per_molecule=n_per, n_molecules=n_mol,
                      width_deg=rst.get("width_deg"), k=rst.get("k_kj_per_mol_rad2"))
    for f in system.getForces():
        if f.getForceGroup() != RESTRAINT_FORCE_GROUP:
            f.setForceGroup(0)
    # optional X-H constraints at the fitted equilibrium lengths (protocol `constraints: HBonds`)
    cons = str(proto.get("constraints", "none")).lower()
    n_cons = 0
    if cons == "hbonds":
        hb = next(f for f in system.getForces() if isinstance(f, openmm.HarmonicBondForce))
        heavy_h = lambda i: system.getParticleMass(i).value_in_unit(u.dalton) < 1.5  # noqa: E731
        for b in range(hb.getNumBonds()):
            i, j, r0, _k = hb.getBondParameters(b)
            if heavy_h(i) or heavy_h(j):
                system.addConstraint(i, j, r0)
                n_cons += 1
    elif cons != "none":
        raise RuntimeError(f"unknown constraints setting {cons!r} (none | HBonds)")
    if dt_fs > 1.0 and n_cons == 0:
        raise RuntimeError(f"timestep {dt_fs} fs without constraints: presto FFs are fitted unconstrained (use 1 fs)")
    if any(isinstance(f, openmm.MonteCarloBarostat) for f in system.getForces()):
        raise RuntimeError("system.xml already holds a barostat")
    baro = openmm.MonteCarloBarostat(1.0 * u.bar, 300.0 * u.kelvin, int(proto.get("barostat_frequency", 25)))
    baro.setRandomNumberSeed(seed)
    system.addForce(baro)
    integ = openmm.LangevinMiddleIntegrator(300.0 * u.kelvin, float(proto.get("friction_per_ps", 1.0)) / u.picosecond,
                                            dt_fs * u.femtosecond)
    integ.setRandomNumberSeed(seed)
    plat = openmm.Platform.getPlatformByName(args.platform)
    props = {"Precision": args.precision} if args.platform in ("CUDA", "OpenCL") else {}
    ctx = openmm.Context(system, integ, plat, props)
    device = plat.getPropertyValue(ctx, "DeviceName") if args.platform == "CUDA" else args.platform
    ev("INFO", "context created", platform=args.platform, device=device, n_atoms=system.getNumParticles(),
       n_molecules=n_mol, ez_restraints=len(restraints["dihedrals"]) * n_mol, timestep_fs=dt_fs,
       constraints=cons, n_constraints=n_cons)

    # ---------------------------------------------------------------- start or resume
    segments = proto["segments"]
    if prog_path.exists() and (out / "state.xml").exists():
        prog = json.loads(prog_path.read_text())
        ctx.setState(openmm.XmlSerializer.deserialize((out / "state.xml").read_text()))
        prog["part"] = prog.get("part", 0) + 1
        ev("INFO", "resumed", segment=segments[prog["seg"]]["name"] if prog["seg"] < len(segments) else "done",
           step=prog["step"], part=prog["part"])
        # drop log rows written after the checkpoint (they are recomputed)
        if csv_path.exists():
            rows = list(csv.DictReader(open(csv_path)))
            keep = [r for r in rows if int(r["step"]) <= prog["step"]]
            with open(csv_path, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                wr.writeheader()
                wr.writerows(keep)
    else:
        prog = {"seg": 0, "seg_step": 0, "step": 0, "part": 0, "targets": {}, "extensions": {}, "convergence": {},
                "snap_candidates": [], "done": False}
        if args.stage == "production":
            if not args.start_state or not args.start_state.exists():
                raise RuntimeError("production needs --start-state (anneal snapshot)")
            snap = openmm.XmlSerializer.deserialize(args.start_state.read_text())
            ctx.setPeriodicBoxVectors(*snap.getPeriodicBoxVectors())
            ctx.setPositions(snap.getPositions())
            seg0 = segments[0]
            t0 = float(seg0.get("T_start_K", seg0.get("T_K", 300.0)))
            ctx.setVelocitiesToTemperature(t0 * u.kelvin, seed)
            ev("INFO", "started from snapshot, velocities redrawn", snapshot=str(args.start_state), T_K=t0, seed=seed)
        else:
            ctx.setPeriodicBoxVectors(*pdb.topology.getPeriodicBoxVectors())
            ctx.setPositions(pdb.positions)
            ev("INFO", "started from packed.pdb")
    if prog.get("done"):
        ev("INFO", "protocol already complete")
        return 0

    wb = WandbSoft({"mol": args.id, "stage": args.stage, "replica": args.replica, "protocol": proto,
                    "n_molecules": n_mol, "device": device})
    # live aggregation analysis (same code as the offline job; soft: never stops the MD)
    ana_cfg = {"live": True, "every_ps": 50.0, "rdf_segments": ["production"], "rdf_push_ns": 5.0,
               **(proto.get("analysis") or {})}
    fa, ana_steps, rdf_push_steps, ana_fh, ana_w = None, 0, 0, None, None
    if ana_cfg.get("live"):
        try:
            from mdwf.analysis.frame import FrameAnalyzer
            from mdwf.analysis.groups import groups_from_build
            fa = FrameAnalyzer(groups_from_build(args.build_dir, args.id, ana_cfg.get("cc_rdf_positions")), n_mol,
                               ana_cfg.get("thresholds"))
            ana_steps = int(round(float(ana_cfg["every_ps"]) * steps_per_ps))
            rdf_push_steps = int(round(float(ana_cfg["rdf_push_ns"]) * 1000 * steps_per_ps))
            ev("INFO", "live analysis on", every_ps=ana_cfg["every_ps"], ring_groups=fa.labels,
               chains=sorted(set(fa.chain_kind)), backend=fa.backend)
        except Exception as exc:
            fa = None
            ev("WARN", "live analysis off (MD continues)", error=str(exc)[:200])
    csv_new = not csv_path.exists()
    csv_fh = open(csv_path, "a", newline="")
    csv_w = csv.DictWriter(csv_fh, fieldnames=CSV_FIELDS)
    if csv_new:
        csv_w.writeheader()

    def checkpoint(reason: str):
        st = ctx.getState(getPositions=True, getVelocities=True, getParameters=True, enforcePeriodicBox=False)
        tmp = out / "state.xml.tmp"
        tmp.write_text(openmm.XmlSerializer.serialize(st))
        tmp.replace(out / "state.xml")
        try:
            (out / "state.chk.tmp").write_bytes(ctx.createCheckpoint())
            (out / "state.chk.tmp").replace(out / "state.chk")
        except Exception as exc:
            log.warning("binary checkpoint failed (state.xml is the restart file): %s", exc)
        write_json(prog_path, prog)
        csv_fh.flush()
        if ana_fh is not None:
            ana_fh.flush()
        log.info("checkpoint (%s) at step %d", reason, prog["step"])

    def worst_ez() -> float:
        if not restraints["dihedrals"]:
            return 0.0
        xyz = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)
        return max(max(deviations_deg(xyz, restraints, offset=k * n_per)) for k in range(n_mol))

    def set_T(T: float):
        integ.setTemperature(T * u.kelvin)
        ctx.setParameter(openmm.MonteCarloBarostat.Temperature(), T)

    def set_P(P: float | None):
        if P is not None:
            ctx.setParameter(openmm.MonteCarloBarostat.Pressure(), P)

    last_ckpt = last_prog = time.time()
    ckpt_s = float(proto.get("checkpoint_every_min", 30)) * 60
    prog_s = float(proto.get("progress_every_min", 10)) * 60
    seg_rows: list[dict] = []
    t_window: list[float] = []     # instantaneous T of the last T_AVG_PS (running average for the warning)
    t_avg_n = max(1, int(round(float(proto.get("temperature_warn_avg_ps", 50.0)) / float(proto.get("report_every_ps", 1.0)))))
    t_warn_k = float(proto.get("temperature_warn_K", 10.0))
    last_t_warn = 0.0

    # ---------------------------------------------------------------- segments
    while prog["seg"] < len(segments):
        seg = segments[prog["seg"]]
        name = seg["name"]
        if seg.get("type") == "minimise":
            if prog["seg_step"] == 0:
                e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                openmm.LocalEnergyMinimizer.minimize(ctx, float(seg.get("tolerance_kj_mol_nm", 10.0)),
                                                     int(seg.get("max_iterations", 5000)))
                e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                ev("INFO", "minimised", E_before=round(e0, 1), E_after=round(e1, 1), worst_ez_deg=round(worst_ez(), 1))
                if not math.isfinite(e1):
                    ev("ERROR", "non-finite energy after minimisation")
                    return 1
            prog.update(seg=prog["seg"] + 1, seg_step=0)
            checkpoint("segment end")
            continue

        npt = seg.get("ensemble", "NPT").upper() == "NPT"
        baro.setFrequency(int(proto.get("barostat_frequency", 25)) if npt else 0)
        ctx.reinitialize(preserveState=True)
        set_P(seg.get("P_bar"))
        # length / ramp
        if "T_start_K" in seg:
            Ta, Tb = float(seg["T_start_K"]), float(seg["T_end_K"])
            length_ns = float(seg["length_ns"]) if "length_ns" in seg else abs(Tb - Ta) / float(seg["rate_K_per_ns"])
        else:
            Ta = Tb = float(seg["T_K"])
            length_ns = float(seg.get("length_ns", seg.get("min_ns", 0)))
        ramp_steps = max(1, int(round(length_ns * 1000 * steps_per_ps)))
        target = prog["targets"].get(name, ramp_steps)
        prog["targets"][name] = target
        upd = int(round(float(seg.get("T_update_ps", 1.0)) * steps_per_ps))
        conv = "min_ns" in seg
        traj_every = int(round(float(seg.get("trajectory_every_ps", traj_default_ps)) * steps_per_ps))
        snaps = seg.get("snapshots")
        if snaps and args.n_snapshots:
            snaps = {**snaps, "n": args.n_snapshots}
        snap_every = int(round(float(snaps["from_last_ns"]) * 1000 * steps_per_ps / snaps["n"])) if snaps else None

        def T_at(s):  # piecewise-constant linear ramp
            if Ta == Tb:
                return Ta
            s_upd = (s // upd) * upd
            return Ta + (Tb - Ta) * min(1.0, s_upd / ramp_steps)

        set_T(T_at(prog["seg_step"]))
        if prog["seg_step"] == 0:
            ev("INFO", f"segment {name} start", ensemble=seg.get("ensemble", "NPT"), T_start=Ta, T_end=Tb,
               P_bar=seg.get("P_bar"), length_ns=round(target / steps_per_ps / 1000, 3), equilibration=conv)
        # rows of this segment so far (for the drift test after a restart)
        seg_rows = []
        if csv_path.exists():
            csv_fh.flush()
            seg_rows = [{"time_ps": float(r["time_ps"]), "density_g_cm3": float(r["density_g_cm3"])}
                        for r in csv.DictReader(open(csv_path)) if r["segment"] == name]
        traj_path = out / f"traj_{name}_part{prog['part']}.dcd"
        dcd = None
        t_wall, s_wall = time.time(), prog["step"]

        while True:
            while prog["seg_step"] < target:
                n = min(report_steps, target - prog["seg_step"])
                try:
                    integ.step(n)
                except openmm.OpenMMException as exc:      # e.g. "Particle coordinate is NaN"
                    ev("ERROR", "integration failed (NaN/instability)", step=prog["step"], segment=name,
                       error=str(exc)[:200], last_density=seg_rows[-1]["density_g_cm3"] if seg_rows else None)
                    wb.alert("NaN", f"{args.id} {args.stage} {name} step {prog['step']}: {exc}")
                    (out / "NAN").write_text(f"segment={name} step={prog['step']} error={exc}\n")
                    return 1
                prog["seg_step"] += n
                prog["step"] += n
                Tt = T_at(prog["seg_step"])
                set_T(Tt)
                st = ctx.getState(getEnergy=True)
                pe = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                ke = st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
                if not (math.isfinite(pe) and math.isfinite(ke)):
                    ev("ERROR", "NaN/inf energy", step=prog["step"], segment=name)
                    wb.alert("NaN", f"{args.id} {args.stage} {name} step {prog['step']}")
                    checkpoint("nan")
                    return 1
                er = ctx.getState(getEnergy=True, groups={RESTRAINT_FORCE_GROUP}).getPotentialEnergy() \
                    .value_in_unit(u.kilojoule_per_mole)
                vol = ctx.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3)
                rho = total_mass_amu * AMU_G / (vol * 1e-21)
                ndof = 3 * system.getNumParticles() - system.getNumConstraints() - (
                    3 if any(isinstance(f, openmm.CMMotionRemover) for f in system.getForces()) else 0)
                T_inst = 2 * ke * 1000 / (ndof * 8.314462618)
                el = time.time() - t_wall
                nsd = (prog["step"] - s_wall) * dt_fs * 1e-6 / max(el, 1e-9) * 86400
                row = {"step": prog["step"], "time_ps": round(prog["seg_step"] / steps_per_ps, 3), "segment": name,
                       "T_target_K": round(Tt, 2), "T_K": round(T_inst, 2), "P_target_bar": seg.get("P_bar", ""),
                       "PE_kj_mol": round(pe, 2), "KE_kj_mol": round(ke, 2), "restraint_kj_mol": round(er, 4),
                       "volume_nm3": round(vol, 4), "density_g_cm3": round(rho, 6), "ns_per_day": round(nsd, 2)}
                csv_w.writerow(row)
                seg_rows.append({"time_ps": row["time_ps"], "density_g_cm3": rho})
                if prog["step"] % wandb_steps == 0:
                    wb.log({"segment_index": prog["seg"], "T_target": Tt, "T": T_inst, "PE": pe, "KE": ke,
                            "restraint_energy": er, "density": rho, "volume": vol, "ns_per_day": nsd},
                           step=prog["step"])
                if fa is not None and ana_steps and prog["step"] % ana_steps == 0:
                    try:
                        ta = time.time()
                        sp = ctx.getState(getPositions=True, enforcePeriodicBox=False)
                        L_A = sp.getPeriodicBoxVectors()[0][0].value_in_unit(u.angstrom)
                        acc = name in ana_cfg.get("rdf_segments", [])
                        m = fa.update(sp.getPositions(asNumpy=True).value_in_unit(u.angstrom), L_A, accumulate=acc)
                        m["analysis_s"] = time.time() - ta
                        wb.log({f"ana/{k}": v for k, v in m.items()}, step=prog["step"])
                        if ana_fh is None:
                            new = not (out / "analysis_live.csv").exists()
                            ana_fh = open(out / "analysis_live.csv", "a", newline="")
                            ana_w = csv.DictWriter(ana_fh, fieldnames=["step", "segment", *m.keys()],
                                                   extrasaction="ignore")
                            if new:
                                ana_w.writeheader()
                        ana_w.writerow({"step": prog["step"], "segment": name, **m})
                        if acc and rdf_push_steps and prog["seg_step"] % rdf_push_steps == 0:
                            res = fa.finalize()
                            curves = {n: (d["r_A"], d["g"], "r_A", "g") for n, d in res["rdf"].items()}
                            if res["p2_r"]:
                                curves["P2(r) core planes"] = (res["p2_r"]["r_A"], res["p2_r"]["P2"], "r_A", "P2")
                            for k, d in res["e2e"].items():
                                curves[f"end-to-end {k}"] = (d["r_A"], d["p"], "r_A", "p")
                            wb.log_curves(curves, prog["step"], f"live_{name}")
                    except Exception as exc:
                        ev("WARN", "live analysis failed and is now off (MD continues)", error=str(exc)[:200])
                        fa = None
                if not 0.3 <= rho <= 2.0 and npt and prog["seg_step"] > 50 * report_steps and name != "compress":
                    wb.alert("density", f"{args.id} {name} density {rho:.3f}")
                # warn on the 50 ps running mean (instantaneous T of a 14-23k atom box fluctuates by ~5 K at 650 K);
                # during a ramp the target moves, so compare with the mean target over the same window
                t_window.append(T_inst - Tt)
                if len(t_window) > t_avg_n:
                    t_window.pop(0)
                if len(t_window) == t_avg_n and abs(sum(t_window) / t_avg_n) > t_warn_k \
                        and time.time() - last_t_warn > 600:
                    ev("WARN", f"temperature off target ({t_avg_n} ps mean)", mean_offset_K=round(sum(t_window) / t_avg_n, 2),
                       target=Tt, step=prog["step"])
                    last_t_warn = time.time()
                if traj_every and prog["seg_step"] % traj_every == 0:
                    if dcd is None:
                        fh = open(traj_path, "wb")
                        dcd = (app.DCDFile(fh, pdb.topology, dt_fs * u.femtosecond, firstStep=prog["step"],
                                           interval=traj_every), fh)
                    p = ctx.getState(getPositions=True, enforcePeriodicBox=False)
                    dcd[0].writeModel(p.getPositions(), periodicBoxVectors=p.getPeriodicBoxVectors())
                if snap_every and prog["seg_step"] % snap_every == 0:
                    sp = out / "snapshots" / "candidates" / f"cand_{prog['step']}.xml"
                    sp.parent.mkdir(parents=True, exist_ok=True)
                    sstate = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
                    sp.write_text(openmm.XmlSerializer.serialize(sstate))
                    prog["snap_candidates"].append({"step": prog["step"], "time_ps": row["time_ps"], "path": str(sp)})
                    keep = snaps["n"] + 2
                    for old in prog["snap_candidates"][:-keep]:
                        Path(old["path"]).unlink(missing_ok=True)
                    prog["snap_candidates"] = prog["snap_candidates"][-keep:]
                now = time.time()
                if now - last_prog > prog_s:
                    eta_h = (target - prog["seg_step"]) * dt_fs * 1e-6 / max(nsd, 1e-9) * 24
                    log.info("progress %s: %.2f/%.2f ns, T %.1f/%.1f K, density %.4f, %.1f ns/day, segment ETA %.1f h",
                             name, prog["seg_step"] / steps_per_ps / 1000, target / steps_per_ps / 1000, T_inst, Tt,
                             rho, nsd, eta_h)
                    last_prog = now
                if now - last_ckpt > ckpt_s:
                    checkpoint("periodic")
                    last_ckpt = now
                if _STOP["usr1"]:
                    checkpoint("USR1: wall-time limit near")
                    ev("INFO", "stopping for resubmission", step=prog["step"], segment=name)
                    wb.finish()
                    return EXIT_RESUBMIT

            # segment length reached
            if not conv:
                break
            res = drift_test(seg_rows, float(seg["window_ns"]), dt_fs)
            res["at_ns"] = round(prog["seg_step"] / steps_per_ps / 1000, 3)
            prog["convergence"].setdefault(name, []).append(res)
            ok = res.get("drift_percent", 1e9) < max_drift
            ev("INFO" if ok else "WARN", f"density test {name}: {'converged' if ok else 'not converged'}", **res,
               threshold_percent=max_drift)
            if ok:
                break
            if target + int(round(float(seg["extend_ns"]) * 1000 * steps_per_ps)) > \
                    int(round(float(seg["max_ns"]) * 1000 * steps_per_ps)) + 1:
                checkpoint("not converged")
                (out / "NOT_CONVERGED").write_text(json.dumps({"segment": name, **res, "max_ns": seg["max_ns"]}) + "\n")
                ev("ERROR", f"segment {name} not converged at max_ns={seg['max_ns']}", **res)
                wb.alert("not converged", f"{args.id} {args.stage} {name}: drift {res.get('drift_percent')}%")
                wb.finish()
                return EXIT_NOT_CONVERGED
            target += int(round(float(seg["extend_ns"]) * 1000 * steps_per_ps))
            prog["targets"][name] = target
            prog["extensions"][name] = prog["extensions"].get(name, 0) + 1
            ev("INFO", f"extending {name}", new_length_ns=round(target / steps_per_ps / 1000, 3))

        if dcd is not None:
            dcd[1].close()
        if snaps:
            cands = prog["snap_candidates"][-snaps["n"]:]
            if len(cands) < snaps["n"]:
                ev("ERROR", "not enough snapshot candidates", have=len(cands), need=snaps["n"])
                return 1
            sdir = out / "snapshots"
            com_prev, msd = None, []
            masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(n_per)])
            for r, c in enumerate(cands, start=1):
                txt = Path(c["path"]).read_text()
                (sdir / f"snapshot_r{r}.xml").write_text(txt)
                xyz = openmm.XmlSerializer.deserialize(txt).getPositions(asNumpy=True).value_in_unit(u.nanometer)
                com = np.array([(xyz[k * n_per:(k + 1) * n_per] * masses[:, None]).sum(0) / masses.sum()
                                for k in range(n_mol)])
                if com_prev is not None:
                    msd.append(float(((com - com_prev) ** 2).sum(1).mean()))
                com_prev = com
            L = float(meta["conformer"]["longest_dimension_nm"])
            info = {"snapshots": [{"replica": r, "step": c["step"], "time_ps": c["time_ps"]}
                                  for r, c in enumerate(cands, start=1)],
                    "com_msd_between_consecutive_nm2": [round(x, 3) for x in msd],
                    "molecule_longest_dimension_nm": L,
                    "msd_over_L2": [round(x / L ** 2, 3) for x in msd]}
            write_json(sdir / "snapshots.json", info)
            ev("INFO", "snapshot pool written", **info)
        ev("INFO", f"segment {name} done", length_ns=round(prog["seg_step"] / steps_per_ps / 1000, 3),
           extensions=prog["extensions"].get(name, 0), worst_ez_deg=round(worst_ez(), 1))
        prog.update(seg=prog["seg"] + 1, seg_step=0)
        checkpoint("segment end")
        last_ckpt = time.time()

    # ---------------------------------------------------------------- final checks
    last = segments[-1]
    T_final = float(last.get("T_end_K", last.get("T_K", 300.0)))
    rows = [r for r in csv.DictReader(open(csv_path)) if r["segment"] == last["name"]]
    tail = [float(r["T_K"]) for r in rows[-100:]] if rows else []   # last <=100 ps of the final segment only
    worst = worst_ez()
    # per-molecule convergence record: one entry per adaptive (min_ns) segment, so a run can be shown to
    # have reached the same criterion rather than the same wall-time. (A relaxation time tau from the slow
    # structural observable is added here once that criterion is in place; see recommendation 3.)
    conv_summary = {}
    for seg in segments:
        if "min_ns" not in seg:
            continue
        nm = seg["name"]
        hist = prog["convergence"].get(nm, [])
        last = hist[-1] if hist else {}
        drift = last.get("drift_percent")
        met = drift is not None and drift < max_drift
        conv_summary[nm] = {
            "property": proto.get("convergence", {}).get("property", "density"),
            "threshold_percent": max_drift, "min_ns": seg.get("min_ns"), "max_ns": seg.get("max_ns"),
            "window_ns": seg.get("window_ns"), "extend_ns": seg.get("extend_ns"),
            "n_checks": len(hist), "n_extensions": prog["extensions"].get(nm, 0),
            "converged": met, "converged_at_ns": last.get("at_ns") if met else None,
            "final_drift_percent": round(drift, 4) if drift is not None else None,
            "final_rsd_percent": round(last["rsd_percent"], 4) if last.get("rsd_percent") is not None else None,
            "margin_percent": round(max_drift - drift, 4) if drift is not None else None,
        }
    checks = {"final_T_mean_K": round(float(np.mean(tail)), 2) if tail else None, "final_T_target_K": T_final,
              "worst_ez_deviation_deg": round(worst, 1),
              "trajectories": sorted(p.name for p in out.glob("traj_*.dcd")),
              "convergence": prog["convergence"], "extensions": prog["extensions"],
              "convergence_summary": conv_summary,
              "total_ns": round(prog["step"] * dt_fs * 1e-6, 3), "device": device}
    bad = []
    if tail and abs(np.mean(tail) - T_final) > 5:
        bad.append(f"final mean T {np.mean(tail):.1f} K is not within 5 K of {T_final}")
    if worst >= 90:
        bad.append(f"an E/Z dihedral is {worst:.0f} deg from its reference")
    if not checks["trajectories"]:
        bad.append("no trajectory written")
    if args.stage == "anneal" and len(list((out / "snapshots").glob("snapshot_r*.xml"))) < 1:
        bad.append("no snapshots")
    checks["failures"] = bad
    prog["done"] = not bad
    write_json(out / "final_checks.json", checks)
    checkpoint("protocol end")
    csv_fh.close()
    if ana_fh is not None:
        ana_fh.close()
    wb.finish()
    for b in bad:
        ev("ERROR", b)
    ev("INFO" if not bad else "ERROR", "protocol finished",
       **{k: v for k, v in checks.items() if k not in ("convergence", "convergence_summary")})
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
