#!/usr/bin/env python3
"""Submit the MD pipeline to Slurm on CREATE, chained with dependencies. Idempotent.

Run on a login node, from the repo checkout (needs python3 + pyyaml: use the openmm_prod env python).

  Nothing about the run is hard-coded: the run folder and the molecule list are arguments.
  The run folder comes from --run-root, else $MDWF_RUN_ROOT, else you are asked. It is always shown and you must
  confirm it (y/N) before anything is written or submitted (--yes skips the question for non-interactive use).

  Phase 1 (before the stubs are known):
      python scripts/submit_pipeline.py --phase prepare --molecules my_set.csv [--pack-config pack.yaml] [--protocol-dir dir] [--auto]
        creates <run_root>/batch/, freezes copies of the inputs in <run_root>/batch/inputs/ (molecules.csv, pack.yaml,
        protocols/*.yaml), writes ids.txt and submits `prepare`. With --auto, prepare submits phase 2 when done.
  Pilot (set the presto --time from measured wall time and GPU memory):
      python scripts/submit_pipeline.py --phase rest --pilot
  Phase 2 (everything else, only what is missing; stages read the frozen inputs, not your originals):
      python scripts/submit_pipeline.py --phase rest
        presto_fit (array over unique stubs) -> build -> pack -> anneal -> production -> qc
  Re-run any time: stages whose DONE marker exists are skipped.

Options: --dry-run (print the sbatch commands), --interruptible-md (opt in to interruptible_gpu for anneal/production),
         --stages build,pack (restrict phase 2), --status (read-only table of markers).
It never cancels anything. It reads files only, plus `sbatch`.
"""
import argparse
import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("pyyaml missing: activate the openmm_prod env (micromamba activate openmm_prod)")

REPO = Path(__file__).resolve().parent.parent
STAGES = ["prepare", "presto_fit", "build", "pack", "anneal", "production", "analysis"]


CLUSTER = yaml.safe_load((REPO / "config" / "cluster.yaml").read_text())


def die(msg):
    sys.exit(f"ERROR: {msg}")


class Submitter:
    def __init__(self, run_root, args):
        self.run_root, self.args = run_root, args
        self._fake = 1000

    def sbatch(self, stage, script, array=None, dep=None, name=None, env=None, stage_cfg_override=None):
        sc = dict(CLUSTER["stages"][stage])
        if stage_cfg_override:
            sc.update(stage_cfg_override)
        if not DRY:
            (self.run_root / "logs" / stage).mkdir(parents=True, exist_ok=True)
        cmd = ["sbatch", "--parsable", f"--job-name={name or stage}",
               f"--partition={sc['partition']}", f"--cpus-per-task={sc['cpus']}",
               f"--mem={sc['mem']}", f"--time={sc['time']}"]
        if sc.get("gres"):
            cmd.append(f"--gres={sc['gres']}")
            bad = CLUSTER.get("gpu_exclude_nodes") or []
            if bad:
                cmd.append("--exclude=" + ",".join(bad))
        acct = CLUSTER.get("account")
        if acct and "matta_gpu" in sc["partition"].split(","):
            cmd.append(f"--account={acct}")
        if array:
            cap = sc.get("max_concurrent")
            cmd.append(f"--array={array}" + (f"%{cap}" if cap else ""))
        if dep:
            cmd.append(f"--dependency={dep}")
        # exact resource options, so a job that resubmits itself (MD wall-time limit) asks for the same again
        resub = [c for c in cmd[2:] if c.startswith(("--partition", "--cpus-per-task", "--mem", "--time", "--gres", "--account", "--exclude"))]
        if script in ("anneal.sbatch", "production.sbatch", "md_group.sbatch"):
            resub.append("--signal=B:USR1@300")
        export = {"MDWF_ROOT": str(REPO), "RUN_ROOT": str(self.run_root),
                  "N_REPLICAS": str(self.args.replicas), "N_SNAPSHOT_POOL": str(CLUSTER["snapshot_pool"]),
                  "MDWF_SBATCH_OPTS": " ".join(resub)}
        if env:
            export.update(env)
        # values go through the environment (--export=ALL), because they may contain spaces or commas
        cmd.append("--export=ALL")
        sub_env = {**os.environ, **export}
        cmd.append(str(REPO / "slurm" / script))
        if self.args.dry_run:
            self._fake += 1
            print("DRY  ", " ".join(cmd), "|", " ".join(f"{k}={v}" for k, v in export.items() if k != "MDWF_ROOT"))
            return str(self._fake)
        out = subprocess.run(cmd, cwd=self.run_root, capture_output=True, text=True, env=sub_env)
        if out.returncode:
            die(f"sbatch failed for {stage}: {out.stderr.strip()}")
        jid = out.stdout.strip().split(";")[0]
        print(f"submitted {stage:<10} job {jid}  {('array ' + array) if array else ''} {('dep ' + dep) if dep else ''}")
        return jid


def ranges(idx):
    """[1,2,3,5,7,8] -> '1-3,5,7-8'"""
    idx = sorted(idx)
    parts, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        parts.append(str(idx[i]) if i == j else f"{idx[i]}-{idx[j]}")
        i = j + 1
    return ",".join(parts)


def read_ids(batch_dir):
    p = batch_dir / "ids.txt"
    if not p.exists():
        die(f"{p} missing: run --phase prepare first")
    return [l.strip() for l in p.read_text().splitlines() if l.strip()]


def done(path):
    return (path / "DONE").exists()


def status(run_root, args):
    ids = read_ids(run_root / "batch")
    cols = ["prepare", "build", "pack", "anneal"] + [f"prod_r{r}" for r in range(1, args.replicas + 1)]
    print(f"{'ID':<24}" + "".join(f"{c:<10}" for c in cols))
    for i in ids:
        m = run_root / "mols" / i
        row = []
        for c in cols:
            d = m / ("prepare" if c == "prepare" else c.replace("prod_r", "production_r"))
            ok = (d / "OK").exists() if c == "prepare" else (d / "DONE").exists()
            row.append("done" if ok else ("FAILED" if (d / "FAILED").exists() else ("..." if d.exists() else "-")))
        print(f"{i:<24}" + "".join(f"{x:<10}" for x in row))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


DRY = False


def freeze(src, dst):
    """Copy an input into <run_root>/batch/inputs/. Refuse to silently change an already frozen input."""
    src, dst = Path(src), Path(dst)
    if DRY:
        print(f"DRY   freeze {src} -> {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and sha(src) != sha(dst):
        die(f"{dst} already exists and differs from {src}. Inputs are frozen per run folder: "
            f"use a new run folder, or delete that copy yourself if you really mean to change it")
    if not dst.exists():
        shutil.copy2(src, dst)


def phase_prepare(run_root, args):
    if not args.molecules:
        die("--molecules <csv> is required for --phase prepare (columns: id,smiles)")
    csv_path = Path(os.path.abspath(Path(args.molecules).expanduser()))
    if not csv_path.is_file():
        die(f"{csv_path} not found")
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"id", "smiles"} <= set(rows[0]):
        die("molecules csv needs at least the columns id and smiles")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        die("duplicate ids in the molecules csv")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", i) for i in ids):
        die("ids may only contain letters, digits, _ . -")
    inputs = run_root / "batch" / "inputs"
    frozen = inputs / "molecules.csv"
    if frozen.exists() and frozen.read_bytes() != csv_path.read_bytes():
        # array indices must stay stable: only appending new ids at the end is allowed
        old_ids = [r["id"] for r in csv.DictReader(open(frozen, newline=""))]
        if ids[:len(old_ids)] != old_ids:
            die("this run folder already holds a different molecule list. Array indices must stay stable: use a new run folder, "
                "or only append new ids at the END of the same list")
        if not DRY:
            frozen.write_bytes(csv_path.read_bytes())
        print(f"molecule list extended by {len(ids) - len(old_ids)} id(s)")
    else:
        freeze(csv_path, frozen)
    pack_cfg = Path(args.pack_config).expanduser() if args.pack_config else REPO / "config" / "pack.yaml"
    if pack_cfg.is_file():
        freeze(pack_cfg, inputs / "pack.yaml")
    else:
        print(f"WARNING: no pack config at {pack_cfg}; the pack stage will fail until you provide one (--pack-config)")
    proto_dir = Path(args.protocol_dir).expanduser() if args.protocol_dir else REPO / "config" / "protocols"
    found = sorted(proto_dir.glob("*.yaml")) if proto_dir.is_dir() else []
    for p in found:
        freeze(p, inputs / "protocols" / p.name)
    if not found:
        print(f"WARNING: no protocol yaml files in {proto_dir}; anneal/production need anneal.yaml and production.yaml (--protocol-dir)")
    if not DRY:
        (run_root / "mols").mkdir(exist_ok=True)
        (run_root / "batch" / "ids.txt").write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} molecules; inputs {'would be ' if DRY else ''}frozen in {inputs}")
    sub = Submitter(run_root, args)
    sub.sbatch("prepare", "prepare.sbatch", env={"SUBMIT_NEXT": "1" if args.auto else "0"})


def phase_rest(run_root, args):
    batch = run_root / "batch"
    ids = read_ids(batch)
    stubs_tsv = batch / "stubs.tsv"
    if not (batch / "prepare" / "DONE").exists() or not stubs_tsv.exists():
        die("prepare has not finished (batch/prepare/DONE missing)")
    mol_stub = dict(l.split("\t")[:2] for l in stubs_tsv.read_text().splitlines() if l.strip())
    unique = [l.strip() for l in (batch / "stubs_unique.txt").read_text().splitlines() if l.strip()]
    stub_line = {s: n + 1 for n, s in enumerate(unique)}
    want = set(args.stages.split(",")) if args.stages else set(STAGES[1:])
    needs = {"pack": "pack.yaml", "anneal": "protocols/anneal.yaml", "production": "protocols/production.yaml"}
    for st, f in needs.items():
        if st in want and not (batch / "inputs" / f).is_file():
            die(f"stage '{st}' needs batch/inputs/{f}; re-run --phase prepare with --pack-config/--protocol-dir "
                f"(or restrict with --stages)")
    ok_ids = {n + 1: i for n, i in enumerate(ids) if (run_root / "mols" / i / "prepare" / "OK").exists()}
    skipped = [i for i in ids if i not in ok_ids.values()]
    if skipped:
        print(f"skipping {len(skipped)} molecule(s) that failed prepare: {', '.join(skipped[:10])}{' ...' if len(skipped) > 10 else ''}")

    sub = Submitter(run_root, args)
    mdov = {}
    if args.interruptible_md:
        print("NOTE: interruptible_gpu requested: jobs can be killed and CREATE does not requeue them")
        mdov = {"partition": CLUSTER["interruptible"]["partition"], "time": CLUSTER["interruptible"]["time"]}

    # ---- presto fits (one per unique stub still missing)
    need_fit = [s for s in unique if any(mol_stub.get(i) == s for i in ok_ids.values()) and not done(run_root / "presto" / s)]
    fit_job = None
    if "presto_fit" in want and need_fit:
        if args.pilot:
            need_fit = need_fit[:1]
            print(f"PILOT: fitting only stub {need_fit[0]}. Afterwards read wall_s in presto/{need_fit[0]}/manifest.json and "
                  f"gpu_mem_end.txt, then set stages.presto_fit.time in config/cluster.yaml and run again without --pilot.")
        fit_job = sub.sbatch("presto_fit", "presto_fit.sbatch", array=ranges([stub_line[s] for s in need_fit]))
        if args.pilot:
            return
    elif args.pilot:
        print("pilot: nothing to fit (all stub fits done)"); return
    fit_pending = set(need_fit) if fit_job else set()

    def todo(stage, name=None):
        name = name or stage
        return [n for n, i in ok_ids.items() if not done(run_root / "mols" / i / name)]

    # ---- build: depends on the fit of the molecule's stub (array-element dependency)
    build_jobs = []   # (jobid, set(indices))
    if "build" in want:
        pend = todo("build")
        by_dep = {}
        for n in pend:
            s = mol_stub.get(ok_ids[n])
            by_dep.setdefault(s if s in fit_pending else None, []).append(n)
        for s, idx in sorted(by_dep.items(), key=lambda kv: str(kv[0])):
            dep = f"afterok:{fit_job}_{stub_line[s]}" if s else None
            build_jobs.append((sub.sbatch("build", "build.sbatch", array=ranges(idx), dep=dep, name=f"build_{s or 'ready'}"), set(idx)))

    def chain(stage, script, upstream, overrides=None):
        """aftercorr on whichever upstream job covers each index; free arrays for the rest."""
        pend = todo(stage)
        jobs, covered = [], set()
        for jid, s in upstream:
            idx = sorted(set(pend) & s)
            if idx:
                jobs.append((sub.sbatch(stage, script, array=ranges(idx), dep=f"aftercorr:{jid}", stage_cfg_override=overrides), set(idx)))
                covered |= set(idx)
        rest = sorted(set(pend) - covered)
        if rest:
            jobs.append((sub.sbatch(stage, script, array=ranges(rest), stage_cfg_override=overrides), set(rest)))
        return jobs

    pack_jobs = chain("pack", "pack.sbatch", build_jobs) if "pack" in want else []
    if (args.md_grouping or CLUSTER.get("md_group_by", "stub")) == "stub":
        return md_grouped(run_root, args, sub, ok_ids, mol_stub, unique, want, pack_jobs, mdov)
    anneal_jobs = chain("anneal", "anneal.sbatch", pack_jobs, mdov) if "anneal" in want else []

    # ---- production: array n -> (molecule line, replica); waits for ALL tasks of the anneal job covering the molecule
    prod_jobs = []
    if "production" in want:
        R = args.replicas
        pend = []
        for n, i in ok_ids.items():
            for r in range(1, R + 1):
                if not done(run_root / "mols" / i / f"production_r{r}"):
                    pend.append((n - 1) * R + r)
        covered = set()
        for jid, s in anneal_jobs:
            idx = [k for k in pend if ((k - 1) // R + 1) in s]
            if idx:
                prod_jobs.append(sub.sbatch("production", "production.sbatch", array=ranges(idx), dep=f"afterok:{jid}", stage_cfg_override=mdov))
                covered |= set(idx)
        rest = sorted(set(pend) - covered)
        if rest:
            prod_jobs.append(sub.sbatch("production", "production.sbatch", array=ranges(rest), stage_cfg_override=mdov))

    if "analysis" in want:
        submit_analysis(run_root, args, sub, ok_ids, prod_jobs)

    if not sub.args.dry_run:
        print("\nWatch: squeue --me   |   python scripts/submit_pipeline.py --status")
        print("If an MD job hit the wall time it checkpoints, exits 75 and resubmits itself; downstream afterok jobs then stay "
              "pending (DependencyNeverSatisfied). Once it has finished, re-run --phase rest to attach what is missing; "
              "cancel the stuck dependants yourself (scancel <jobid>).")


def ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        die("aborted: no answer")


def resolve_run_root(args):
    """Run folder: --run-root, else $MDWF_RUN_ROOT, else ask. Always show it and ask for confirmation."""
    raw = args.run_root or os.environ.get("MDWF_RUN_ROOT")
    interactive = sys.stdin.isatty()
    if not raw:
        if not interactive:
            die("no run folder: pass --run-root (or set MDWF_RUN_ROOT)")
        raw = ask("Run folder (absolute path, e.g. a folder on /scratch, not /rds): ")
    run_root = Path(raw).expanduser()
    if not run_root.is_absolute():
        die(f"{run_root} is not an absolute path")
    # Normalise only: do NOT resolve symlinks (/scratch -> /cephfs/volumes/...), so the path shown for
    # confirmation is the one you typed and the /scratch and /rds checks see the real prefix.
    run_root = Path(os.path.normpath(run_root))
    real = os.path.realpath(run_root)
    if str(run_root).startswith("/rds") or "/hpc_rds" in real or real.startswith("/rds"):
        die("/rds is not mounted on compute nodes: use a folder on /scratch")
    warn = []
    if not str(run_root).startswith("/scratch"):
        warn.append("is not under /scratch (home has a 50 GiB quota; only /scratch is meant for run data)")
    if str(run_root).startswith("/users"):
        warn.append("is in your HOME")
    state = "EXISTS (will be reused; finished stages are skipped)" if run_root.exists() else "does not exist (will be created)"
    print(f"\nRun folder: {run_root}\n  {state}")
    for w in warn:
        print(f"  WARNING: {w}")
    if not args.yes:
        if not interactive:
            die("not an interactive terminal: re-run with --yes to confirm the folder above")
        if ask("Use this folder? [y/N] ").lower() not in ("y", "yes"):
            die("aborted: folder not confirmed")
    return run_root


def submit_analysis(run_root, args, sub, ok_ids, prod_jobs):
    """Offline analysis per molecule x replica (index (line-1)*R + r, like production); waits for the production
    jobs submitted in this call (afterany: each task checks its own production DONE marker and fails clearly)."""
    R = args.replicas
    idx = [(n - 1) * R + r for n, i in ok_ids.items() for r in range(1, R + 1)
           if not done(run_root / "mols" / i / f"analysis_r{r}")]
    if not idx:
        return None
    dep = ("afterany:" + ":".join(prod_jobs)) if prod_jobs else None
    return sub.sbatch("analysis", "analysis.sbatch", array=ranges(idx), dep=dep)


def md_grouped(run_root, args, sub, ok_ids, mol_stub, unique, want, pack_jobs, mdov):
    """Default MD mode: the molecules of one stub (chunks of md_group_size) share one GPU job.
    batch/md_groups.txt: one comma-separated group per line (array index = line). Molecules that already finished
    a stage are skipped inside the job; a group is submitted when any member still needs the stage."""
    size = int(CLUSTER.get("md_group_size", 3))
    groups = []
    for s in unique:
        members = [i for i in ok_ids.values() if mol_stub.get(i) == s]
        groups += [members[k:k + size] for k in range(0, len(members), size)]
    gfile = run_root / "batch" / "md_groups.txt"
    text = "\n".join(",".join(g) for g in groups) + "\n"
    if not DRY:
        gfile.write_text(text)
    print("MD groups (one GPU each):")
    for n, g in enumerate(groups, 1):
        print(f"  {n}: {', '.join(g)}")
    R = args.replicas
    md = CLUSTER["stages"]["md_group"]

    def res(group_list):
        k = max(len(g) for g in group_list)
        cpus = int(md["cpus_per_molecule"]) * k
        mem = f"{int(str(md['mem_per_molecule']).rstrip('G')) * k}G"
        return {**mdov, "cpus": cpus, "mem": mem}

    anneal_job = None
    if "anneal" in want:
        idx = [n for n, g in enumerate(groups, 1) if any(not done(run_root / "mols" / i / "anneal") for i in g)]
        if idx:
            dep = ("afterok:" + ":".join(j for j, _ in pack_jobs)) if pack_jobs else None
            anneal_job = sub.sbatch("md_group", "md_group.sbatch", array=ranges(idx), dep=dep, name="md_anneal",
                                    env={"MD_STAGE": "anneal"}, stage_cfg_override=res([groups[n - 1] for n in idx]))
    prod_job = None
    if "production" in want:
        idx = [(n - 1) * R + r for n, g in enumerate(groups, 1) for r in range(1, R + 1)
               if any(not done(run_root / "mols" / i / f"production_r{r}") for i in g)]
        if idx:
            gl = [groups[(k - 1) // R] for k in idx]
            prod_job = sub.sbatch("md_group", "md_group.sbatch", array=ranges(idx),
                                  dep=f"afterok:{anneal_job}" if anneal_job else None, name="md_production",
                                  env={"MD_STAGE": "production"}, stage_cfg_override=res(gl))
    if "analysis" in want:
        submit_analysis(run_root, args, sub, ok_ids, [prod_job] if prod_job else [])
    if not sub.args.dry_run:
        print("\nPer-molecule logs: <run>/logs/md_group/<stage>_<ID>_r<rep>.log; status: --status")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["prepare", "rest"])
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--run-root", help="run folder (else $MDWF_RUN_ROOT, else asked). Always confirmed unless --yes")
    ap.add_argument("--yes", action="store_true", help="confirm the run folder without asking (non-interactive)")
    ap.add_argument("--molecules", help="CSV with columns id,smiles (phase prepare)")
    ap.add_argument("--pack-config", help="pack yaml (default config/pack.yaml)")
    ap.add_argument("--protocol-dir", help="folder with anneal.yaml and production.yaml (default config/protocols)")
    ap.add_argument("--auto", action="store_true", help="prepare submits phase 2 when finished")
    ap.add_argument("--pilot", action="store_true", help="fit only the first missing stub")
    ap.add_argument("--stages", help="comma list to restrict phase 2, e.g. build,pack")
    ap.add_argument("--interruptible-md", action="store_true")
    ap.add_argument("--md-grouping", choices=["stub", "single"], default=None,
                    help="MD mode for this submission: stub = molecules of one stub share a GPU job, single = one "
                         "molecule per GPU job (default: md_group_by in cluster.yaml)")
    ap.add_argument("--replicas", type=int, default=None,
                    help="replicas per molecule (default n_replicas in cluster.yaml). Raising it later submits only the "
                         "new replicas' cooling + production; the hot stage is reused (needs <= snapshot_pool)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.replicas is None:
        args.replicas = int(CLUSTER["n_replicas"])
    if not 1 <= args.replicas <= int(CLUSTER["snapshot_pool"]):
        ap.error(f"--replicas must be between 1 and snapshot_pool ({CLUSTER['snapshot_pool']})")
    global DRY
    DRY = args.dry_run
    if not args.phase and not args.status:
        ap.error("give --phase prepare|rest or --status")

    if args.status:
        args.yes = True   # read-only, nothing to confirm
    elif not args.dry_run and shutil.which("sbatch") is None:
        die("sbatch not found: run this on a CREATE login node (nothing was written)")
    run_root = resolve_run_root(args)
    if args.status:
        return status(run_root, args)
    if args.phase == "rest" and not (run_root / "batch" / "ids.txt").exists():
        die(f"{run_root} is not an initialised run folder: run --phase prepare first")
    if not args.dry_run:
        (run_root / "batch").mkdir(parents=True, exist_ok=True)
    {"prepare": phase_prepare, "rest": phase_rest}[args.phase](run_root, args)


if __name__ == "__main__":
    main()
