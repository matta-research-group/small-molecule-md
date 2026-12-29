#!/bin/bash -l
# One-off installer for the two environments, in SCRATCH (not home: home is 50 GiB).
# Run INSIDE an interactive GPU job, never on the login node (login nodes kill processes after ~30-60 s):
#
#   srun -p matta_gpu -A kcl --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=120 --pty /bin/bash -l
#   bash envs/install_envs.sh [md|check|ppf|presto|all]   (check = verify the md env only)
# or as a batch job (no interactive shell needed):
#   sbatch -p gpu --gres=gpu:1 -c 8 --mem=32G -t 02:00:00 -o install_%j.log envs/install_envs.sh all
# MD env alone can go on a CPU node; set CONDA_OVERRIDE_CUDA for it ONLY (so the CUDA build of OpenMM is chosen):
#   sbatch -p cpu -c 8 --mem=32G -t 02:00:00 --export=ALL,CONDA_OVERRIDE_CUDA=12.4 -o install_md_%j.log envs/install_envs.sh md
#
# The presto pixi env needs CUDA 12.9 and must be installed with NO CONDA_OVERRIDE_CUDA, on a node whose driver supports >= 12.9.
set -Eeuo pipefail
WHAT=${1:-all}
# Under sbatch the script runs from a spool copy, so locate the repo via MDWF_ROOT or the submit dir (submit from the repo root).
if [[ -n "${MDWF_ROOT:-}" ]]; then ROOT=$MDWF_ROOT
elif [[ -n "${SLURM_JOB_ID:-}" && -f "${SLURM_SUBMIT_DIR:-}/config/paths.yaml" ]]; then ROOT=$SLURM_SUBMIT_DIR
else ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
[[ -f "$ROOT/config/paths.yaml" ]] || { echo "ERROR: config/paths.yaml not found under '$ROOT' (submit from the repo root or set MDWF_ROOT)" >&2; exit 1; }
HERE="$ROOT/envs"
cfg() { sed -n "s/^$1:[[:space:]]*//p" "$ROOT/config/paths.yaml" | head -n 1 | sed 's/[[:space:]]*#.*$//; s/^"//; s/"$//' | sed "s#\$USER#$USER#g"; }
driver_cuda_version() {  # highest CUDA version the node's driver supports, e.g. 13.0; empty if unknown
  local v
  # 1) ask the driver itself (libcuda cuDriverGetVersion): independent of nvidia-smi's output format
  v=$(python3 - 2>/dev/null <<'PY' || true
import ctypes
try:
    lib = ctypes.CDLL("libcuda.so.1")
    n = ctypes.c_int()
    if lib.cuDriverGetVersion(ctypes.byref(n)) == 0 and n.value > 0:
        print(f"{n.value // 1000}.{(n.value % 1000) // 10}")
except OSError:
    pass
PY
)
  # 2) fall back to nvidia-smi text, any "CUDA ... Version: X.Y" wording
  if [[ -z "$v" ]]; then
    v=$(nvidia-smi 2>/dev/null | grep -oiE 'CUDA[A-Za-z ]*Version *: *[0-9]+(\.[0-9]+)?' | grep -oE '[0-9]+(\.[0-9]+)?$' | head -n 1 || true)
  fi
  printf '%s' "$v"
}

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "ERROR: not inside a Slurm job. Start an interactive srun job first (see header)." >&2; exit 1; }
echo "node: $(hostname)  job: $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU visible"
echo "driver supports CUDA: $( (driver_cuda_version) 2>/dev/null || true)"

for k in mamba_root envs_root md_env presto_dir presto_min_cuda; do
  [[ -n "$(cfg $k)" ]] || { echo "ERROR: '$k' empty in $ROOT/config/paths.yaml" >&2; exit 1; }
done
echo "repo: $ROOT  envs_root: $(cfg envs_root)  mamba_root: $(cfg mamba_root)"
export MAMBA_ROOT_PREFIX=$(cfg mamba_root)
export CONDA_PKGS_DIRS="$MAMBA_ROOT_PREFIX/pkgs"
export PIXI_HOME="$(cfg envs_root)/pixi_home"
export PIXI_CACHE_DIR="$(cfg envs_root)/pixi_cache"
export PIP_CACHE_DIR="$(cfg envs_root)/pip_cache"     # keep pip's cache out of the 50 GiB home
mkdir -p "$MAMBA_ROOT_PREFIX" "$(cfg envs_root)" "$PIXI_HOME" "$PIXI_CACHE_DIR"

check_md() {  # verify an existing md env without rebuilding it
  command -v micromamba >/dev/null || module load micromamba 2>/dev/null || true
  eval "$(micromamba shell hook -s bash)"
  micromamba activate "${MD_ENV_NAME:-$(cfg md_env)}"
  echo "checking env $CONDA_PREFIX"
  if micromamba list | grep -qi '^ *ambertools'; then echo "ERROR: ambertools got pulled in"; exit 1; fi
  # packmol exits 171 with no input: ignore its exit code, check the banner version is legacy Fortran (< 100)
  { packmol < /dev/null 2>&1 || true; } | grep -m1 -i 'version' 
  micromamba list openmm | grep -E '^ *openmm ' || true   # build string should name cuda (e.g. cuda12...), not cpu
  python -c "import openmm; print('openmm', openmm.__version__); from openmm import Platform; print([Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())])"
  wandb --version
  # AshGC must work: assign charges with the NAGL model the workflow uses (fails the install if not)
  python -c "import MDAnalysis as mda; from MDAnalysis.lib.distances import HAS_DISTOPIA; print('MDAnalysis', mda.__version__, 'distopia', HAS_DISTOPIA); assert HAS_DISTOPIA" || echo "WARNING: MDAnalysis/distopia missing (analysis stage needs them)"
  python -c "import networkx; print('networkx', networkx.__version__)" || echo "WARNING: networkx missing (aggregate-network analysis needs it)"
  python - <<'PY'
from openff.toolkit import Molecule
m = Molecule.from_smiles("CCO")
m.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt")
q = m.partial_charges.m
print("AshGC OK, charges sum", round(float(q.sum()), 6))
PY
  echo "md env checks passed."
}


install_ppf() {  # presto-polymer-frag (truncation + transfer.py) into the md env; needs a GitHub key on CREATE
  command -v micromamba >/dev/null || module load micromamba 2>/dev/null || true
  eval "$(micromamba shell hook -s bash)"
  micromamba activate "${MD_ENV_NAME:-$(cfg md_env)}"
  # transfer.py lives in presto-polymer-frag (private; needs GitHub access from CREATE).
  # The repo has no tags: pin the commit. fe4ad6f = main after PR #3 (transfer.py), pyproject version 0.5.0.
  PPF_REF=${PPF_REF:-fe4ad6fa1574c9247eef04c497f6c4a91c100fad}
  pip install "presto-polymer-frag[openff] @ git+ssh://git@github.com/matta-research-group/presto-polymer-frag.git@$PPF_REF" \
    || echo "WARNING: presto-polymer-frag not installed (private repo / no ssh key / tag name). Install it by hand before the build stage."
  python -c "import presto_polymer_frag as p, importlib.metadata as m; import presto_polymer_frag.transfer; print('presto-polymer-frag', m.version('presto-polymer-frag'), 'transfer.py OK')"
}

install_md() {
  command -v micromamba >/dev/null || module load micromamba 2>/dev/null || true
  command -v micromamba >/dev/null || { echo "micromamba not found. Install it first (see docs.er.kcl.ac.uk) or 'module avail micromamba'."; exit 1; }
  eval "$(micromamba shell hook -s bash)"
  micromamba create -y -n "${MD_ENV_NAME:-$(cfg md_env)}" -f "$HERE/openmm_prod.yml" -vv 2>&1 | tail -n 40   # -vv shows progress if it looks hung
  micromamba activate "$(cfg md_env)"
  install_ppf || true
  check_md
  echo "md env OK. One-off: 'wandb login' (nodes have internet) so jobs can log online."
}

install_presto() {
  export PATH="$PIXI_HOME/bin:$PATH"
  # PIXI_HOME puts the binary in scratch; PIXI_NO_PATH_UPDATE stops the installer editing ~/.bashrc
  command -v pixi >/dev/null || curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION="${PIXI_VERSION:-v0.87.0}" PIXI_HOME="$PIXI_HOME" PIXI_NO_PATH_UPDATE=1 bash
  pixi --version
  unset CONDA_OVERRIDE_CUDA
  local have; have=$(driver_cuda_version)
  [[ -n "$have" ]] || { echo "ERROR: cannot read the driver's CUDA version; nvidia-smi header:"; nvidia-smi | head -n 6; exit 1; }
  echo "node driver supports CUDA $have (need >= $(cfg presto_min_cuda))"
  [[ "$(printf '%s\n%s\n' "$(cfg presto_min_cuda)" "$have" | sort -V | head -n 1)" == "$(cfg presto_min_cuda)" ]] \
    || { echo "ERROR: driver too old on this node, try another GPU node"; exit 1; }
  local d; d=$(cfg presto_dir)
  [[ -d "$d/.git" ]] || git clone https://github.com/cole-group/presto.git "$d"
  git -C "$d" fetch --tags
  git -C "$d" checkout 0.9.0 2>/dev/null || git -C "$d" checkout v0.9.0
  echo "presto commit: $(git -C "$d" rev-parse HEAD) (expected 69a6576...)"
  [[ "$(git -C "$d" rev-parse HEAD)" == 69a6576* ]] || { echo "ERROR: presto 0.9.0 is not commit 69a6576"; exit 1; }
  (cd "$d" && pixi install --locked --environment default)
  echo "presto env OK."
}

case "$WHAT" in
  md) install_md ;;
  check) check_md ;;
  ppf) install_ppf ;;
  presto) install_presto ;;
  all) install_md; install_presto ;;
  *) echo "usage: $0 [md|check|ppf|presto|all]"; exit 1 ;;
esac
