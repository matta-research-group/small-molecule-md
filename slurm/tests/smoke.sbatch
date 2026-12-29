#!/bin/bash -l
#SBATCH --job-name=smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/smoke/%x_%j.out
#SBATCH --error=logs/smoke/%x_%j.err
#SBATCH --open-mode=append
# Smoke test of the shared Slurm plumbing in slurm/common.sh. No science, no molecules.
# Submit from an initialised test run folder (needs <RUN_ROOT>/batch/), e.g.:
#   sbatch -p cpu --export=ALL,MDWF_ROOT=<repo>,RUN_ROOT=$PWD,MODE=env <repo>/slurm/tests/smoke.sbatch
# MODE=env       env activation, packmol banner check, AshGC charges, markers + manifest + protocol_resolved
# MODE=gpu       CUDA driver check (MD minimum; presto minimum reported only), short OpenMM run on CUDA/mixed
# MODE=presto    presto pixi env on a GPU node: driver CUDA >= presto minimum, torch sees the GPU, OpenMM CUDA in the env, presto version
# MODE=resubmit  fake runner gets USR1 near the wall limit, exits 75, job resubmits itself (capped by max_resubmits)
#                submit with --time=00:03:00 --signal=B:USR1@60 and RESUBMITS=<max-1> so it resubmits once, then hits the cap
source "${MDWF_ROOT:?MDWF_ROOT not set}/slurm/common.sh"

MODE=${MODE:-env}
begin_stage "smoke_$MODE" "$RUN_ROOT/smoke/${MODE}_${SLURM_JOB_ID}" "$RUN_ROOT/smoke/manifest.json" "smoke_${MODE}_${SLURM_JOB_ID}" smoke

case "$MODE" in
  env)
    activate_md_env
    check_packmol
    write_protocol_resolved
    python - <<'PY'
from openff.toolkit import Molecule
m = Molecule.from_smiles("c1ccsc1")
m.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt")
print("AshGC thiophene charges sum:", round(float(m.partial_charges.m.sum()), 6))
import presto_polymer_frag.transfer  # noqa: F401
print("presto_polymer_frag.transfer imports")
PY
    end_stage ;;
  gpu)
    activate_md_env
    check_cuda_min "$(cfg md_min_cuda)"
    if check_cuda_min "$(cfg presto_min_cuda)"; then log "this node also meets presto's CUDA $(cfg presto_min_cuda)"; else log "NOTE: this node is too old for presto (needs CUDA $(cfg presto_min_cuda))"; fi
    write_protocol_resolved
    python - <<'PY'
import time
import openmm as mm, openmm.app as app, openmm.unit as u
# 2000 Lennard-Jones particles in a periodic box: exercises the CUDA platform, nothing else
n = 2000
system = mm.System()
box = 4.0
system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic); nb.setCutoffDistance(1.0)
import random; random.seed(1)
pos = []
for i in range(n):
    system.addParticle(39.9); nb.addParticle(0.0, 0.34, 0.996)
    pos.append(mm.Vec3(random.random()*box, random.random()*box, random.random()*box))
system.addForce(nb)
integ = mm.LangevinMiddleIntegrator(300*u.kelvin, 1/u.picosecond, 0.001*u.picoseconds)
plat = mm.Platform.getPlatformByName("CUDA")
ctx = mm.Context(system, integ, plat, {"Precision": "mixed"})
ctx.setPositions(pos); mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
t = time.time(); integ.step(5000); dt = time.time() - t
e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
print(f"CUDA OK: device {plat.getPropertyValue(ctx, 'DeviceName')}, 5000 steps in {dt:.2f} s, PE {e:.1f} kJ/mol")
assert e == e, "NaN energy"
PY
    end_stage ;;
  presto)
    check_cuda_min "$(cfg presto_min_cuda)"
    PRESTO_DIR=$(cfg presto_dir)
    export PATH="$(cfg envs_root)/pixi_home/bin:$PATH" PIXI_CACHE_DIR="$(cfg envs_root)/pixi_cache"
    unset CONDA_OVERRIDE_CUDA
    log "pixi $(pixi --version), presto commit $(git -C "$PRESTO_DIR" rev-parse --short HEAD)"
    write_protocol_resolved
    pixi run --manifest-path "$PRESTO_DIR/pyproject.toml" --environment default --frozen presto version
    pixi run --manifest-path "$PRESTO_DIR/pyproject.toml" --environment default --frozen python - <<'PY'
import torch, openmm
assert torch.cuda.is_available(), "torch: CUDA not available"
print("torch", torch.__version__, "CUDA", torch.version.cuda, "device", torch.cuda.get_device_name(0))
x = torch.randn(2048, 2048, device="cuda"); print("torch matmul OK", float((x @ x).sum()) == float((x @ x).sum()))
p = openmm.Platform.getPlatformByName("CUDA")
s = openmm.System(); s.addParticle(1.0)
ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), p)
print("openmm", openmm.__version__, "CUDA context OK on", p.getPropertyValue(ctx, "DeviceName"))
import aimnet  # noqa: F401  (AIMNet2 MLP used for sampling, test and MSM)
print("aimnet imports")
PY
    end_stage ;;
  resubmit)
    log "resubmit test: RESUBMITS=${RESUBMITS:-0}, cap $(cfg max_resubmits)"
    # fake runner: idles until USR1, then 'checkpoints' and exits 75 like the real runner
    run_resumable bash -c 'trap "echo fake-runner: checkpoint written; exit 75" USR1; for i in $(seq 1 1200); do sleep 1; done; exit 0'
    finish_md ;;
  *) log "unknown MODE=$MODE"; false ;;
esac
