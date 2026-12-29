#!/bin/bash
# Sourced by every slurm/*.sbatch stage script. Not submitted itself.
# Provides: config lookup, per-stage markers (DONE/FAILED), manifest.json, event log,
#           env activation, CUDA check, W&B env, signal-aware resumable MD runner + self-resubmit.
set -Eeuo pipefail

# ---------------------------------------------------------------- config
# sbatch copies the script to a spool dir, so the repo root must be passed in (submit_pipeline.py does this).
MDWF_ROOT="${MDWF_ROOT:-${SLURM_SUBMIT_DIR:-}}"
[[ -f "$MDWF_ROOT/config/paths.yaml" ]] || { echo "ERROR: MDWF_ROOT not set / wrong ('$MDWF_ROOT')" >&2; exit 2; }
export MDWF_ROOT

cfg() {  # cfg <key> : value from config/paths.yaml, $USER expanded
  local v
  v=$(sed -n "s/^$1:[[:space:]]*//p" "$MDWF_ROOT/config/paths.yaml" | head -n 1 | sed 's/[[:space:]]*#.*$//; s/^"//; s/"$//' || true)
  printf '%s' "${v//\$USER/$USER}"
}

# RUN_ROOT is chosen and confirmed by the user in scripts/submit_pipeline.py and passed in via --export.
: "${RUN_ROOT:?RUN_ROOT not set: submit with scripts/submit_pipeline.py (it asks you to confirm the run folder)}"
[[ "$RUN_ROOT" == /* && -d "$RUN_ROOT/batch" ]] || { echo "ERROR: RUN_ROOT='$RUN_ROOT' is not an initialised run folder (run --phase prepare)" >&2; exit 2; }
case "$RUN_ROOT" in /rds/*) echo "ERROR: /rds is not mounted on compute nodes" >&2; exit 2 ;; esac
BATCH=$(basename "$RUN_ROOT")
INPUTS="$RUN_ROOT/batch/inputs"        # frozen copies of molecules.csv, pack.yaml, protocols/ made at --phase prepare
PKG=$(cfg pkg)
export RUN_ROOT BATCH INPUTS
export PYTHONPATH="$MDWF_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
STAGE_START_EPOCH=$(date +%s)

# ---------------------------------------------------------------- logging
log() { echo "$(date -u +%FT%TZ) [${STAGE:-?}${MOL_ID:+/$MOL_ID}] $*"; }

event() {  # event <level> <message>  -> events.jsonl (one JSON line)
  [[ -n "${STAGE_DIR:-}" ]] || return 0
  python3 - "$STAGE_DIR/events.jsonl" "${STAGE:-}" "${MOL_ID:-}" "$1" "$2" <<'PY' || true
import json, sys, time
path, stage, mol, level, msg = sys.argv[1:6]
with open(path, "a") as f:
    f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "level": level,
                        "mol": mol, "stage": stage, "msg": msg}) + "\n")
PY
}

manifest_set() {  # manifest_set <key> <state> [k=v ...]   (locked, safe for parallel replicas)
  [[ -n "${MANIFEST:-}" ]] || return 0
  python3 - "$MANIFEST" "$@" <<'PY'
import fcntl, json, os, sys, time
path, key, state, *kv = sys.argv[1:]
with open(path + ".lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    m = json.load(open(path)) if os.path.exists(path) else {}
    s = m.setdefault(key, {})
    s["state"] = state
    s["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for x in kv:
        k, _, v = x.partition("=")
        s[k] = v
    tmp = path + ".tmp"
    json.dump(m, open(tmp, "w"), indent=2)
    os.replace(tmp, path)
PY
}

# ---------------------------------------------------------------- stage lifecycle
on_err() {
  local rc=$? line=${BASH_LINENO[0]} cmd=${BASH_COMMAND}
  trap - ERR
  log "FAILED rc=$rc at line $line: $cmd"
  event ERROR "failed rc=$rc line=$line cmd=$cmd"
  if [[ -n "${STAGE_DIR:-}" ]]; then
    printf 'rc=%s line=%s cmd=%s job=%s\n' "$rc" "$line" "$cmd" "${SLURM_JOB_ID:-}" > "$STAGE_DIR/FAILED"
  fi
  manifest_set "${MANIFEST_KEY:-$STAGE}" failed "rc=$rc" "job=${SLURM_JOB_ID:-}" || true
  exit "$rc"
}

on_term() {  # Slurm sends TERM at the time limit, on pre-emption (interruptible_*) and on scancel
  trap - TERM ERR
  log "KILLED: SIGTERM (time limit, pre-emption or scancel)"
  event ERROR "killed by SIGTERM"
  [[ -n "${STAGE_DIR:-}" ]] && printf 'killed by SIGTERM job=%s\n' "${SLURM_JOB_ID:-}" > "$STAGE_DIR/FAILED"
  manifest_set "${MANIFEST_KEY:-$STAGE}" killed "job=${SLURM_JOB_ID:-}" || true
  [[ -n "${RUNNER_PID:-}" ]] && kill -TERM "$RUNNER_PID" 2>/dev/null || true
  exit 143
}

begin_stage() {  # begin_stage <stage> <stage_dir> <manifest.json> [manifest_key] [label]
  STAGE=$1; STAGE_DIR=$2; MANIFEST=$3; MANIFEST_KEY=${4:-$1}; MOL_ID=${5:-${MOL_ID:-}}
  mkdir -p "$STAGE_DIR"
  if [[ -f "$STAGE_DIR/DONE" ]]; then log "DONE marker present, nothing to do"; exit 0; fi
  rm -f "$STAGE_DIR/FAILED"
  trap on_err ERR
  trap on_term TERM
  log "start: job=${SLURM_JOB_ID:-} array_task=${SLURM_ARRAY_TASK_ID:-} node=${SLURMD_NODENAME:-$(hostname)} partition=${SLURM_JOB_PARTITION:-}"
  local sout="" serr=""
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then   # exact paths, whatever the --output pattern was
    sout=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *StdOut=//p' | head -n 1 || true)
    serr=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *StdErr=//p' | head -n 1 || true)
  fi
  manifest_set "$MANIFEST_KEY" running "job=${SLURM_JOB_ID:-}" "node=${SLURMD_NODENAME:-$(hostname)}" \
    "start=$(date -u +%FT%TZ)" "slurm_log=$sout" "slurm_err=$serr" "partition=${SLURM_JOB_PARTITION:-}"
  event INFO "start job=${SLURM_JOB_ID:-} node=${SLURMD_NODENAME:-$(hostname)}"
}

begin_mol_stage() {  # begin_mol_stage <stage> <mol_id> [replica]
  local stage=$1; MOL_ID=$2; local rep=${3:-}
  local name=$stage
  if [[ -n "$rep" ]]; then name="${stage}_r${rep}"; fi
  local mol_dir="$RUN_ROOT/mols/$MOL_ID"; mkdir -p "$mol_dir"
  MOL_DIR=$mol_dir
  begin_stage "$stage" "$mol_dir/$name" "$mol_dir/manifest.json" "$name" "$MOL_ID"
}

end_stage() {
  local secs=$(( $(date +%s) - STAGE_START_EPOCH ))
  date -u +%FT%TZ > "$STAGE_DIR/DONE"
  manifest_set "${MANIFEST_KEY:-$STAGE}" done "end=$(date -u +%FT%TZ)" "wall_s=$secs"
  event INFO "done wall_s=$secs"
  log "DONE (wall ${secs}s)"
  # one line per finished stage in the batch summary (stage scripts may add richer checks via the qc stage)
  mkdir -p "$RUN_ROOT/batch"
  echo "${MOL_ID:-NA},${MANIFEST_KEY:-$STAGE},done,$secs,${SLURM_JOB_ID:-}" >> "$RUN_ROOT/batch/batch_log.csv"
}

require_done() {  # require_done <dir_with_DONE> <what>
  [[ -f "$1/DONE" ]] || { log "ERROR: upstream '$2' not finished ($1/DONE missing)"; event ERROR "upstream $2 missing"; return 1; }
}

mol_from_index() {  # molecule ID for this array task (line N of batch/ids.txt)
  local id
  id=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$RUN_ROOT/batch/ids.txt")
  [[ -n "$id" ]] || { echo "ERROR: no molecule for array index ${SLURM_ARRAY_TASK_ID}" >&2; exit 2; }
  printf '%s' "$id"
}

write_protocol_resolved() {  # snapshot of what was run: env, versions, hashes
  {
    echo "stage: $STAGE"; echo "mol: ${MOL_ID:-}"; echo "job: ${SLURM_JOB_ID:-}"; echo "node: ${SLURMD_NODENAME:-$(hostname)}"
    echo "date: $(date -u +%FT%TZ)"
    echo "git_commit: $(git -C "$MDWF_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "run_root: $RUN_ROOT"
    if [[ -d "$INPUTS" ]]; then
      echo "inputs_sha256: $(cd "$INPUTS" && find . -type f | sort | xargs -r sha256sum | sha256sum | cut -d' ' -f1)"
    else
      echo "inputs_sha256: none"
    fi
    echo "config_paths_sha256: $(sha256sum "$MDWF_ROOT/config/paths.yaml" | cut -d' ' -f1)"
    echo "config_cluster_sha256: $(sha256sum "$MDWF_ROOT/config/cluster.yaml" | cut -d' ' -f1)"
    if [[ -n "${PROTOCOL_FILE:-}" && -f "$PROTOCOL_FILE" ]]; then
      echo "protocol_file: $PROTOCOL_FILE"; echo "protocol_sha256: $(sha256sum "$PROTOCOL_FILE" | cut -d' ' -f1)"
    fi
    if [[ -n "${CONDA_PREFIX:-}" ]]; then
      echo "conda_env: $CONDA_PREFIX"; python -c 'import openmm;print("openmm:",openmm.__version__)' 2>/dev/null || true
    fi
  } > "$STAGE_DIR/protocol_resolved.yaml"
}

# ---------------------------------------------------------------- environments
activate_md_env() {
  export MAMBA_ROOT_PREFIX=$(cfg mamba_root)
  command -v micromamba >/dev/null || module load micromamba 2>/dev/null || true
  command -v micromamba >/dev/null || { log "ERROR: micromamba not found (run envs/install_envs.sh first)"; return 1; }
  eval "$(micromamba shell hook -s bash)"
  micromamba activate "$(cfg md_env)"
  # AmberTools must stay out of the MD env (its packmol breaks PBC packing)
  if micromamba list -n "$(cfg md_env)" 2>/dev/null | grep -qi '^ *ambertools'; then
    log "ERROR: ambertools found in $(cfg md_env); remove it"; return 1
  fi
  log "env: $CONDA_PREFIX"
}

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

check_cuda_min() {  # check_cuda_min <min_version> : fail fast if the node driver is too old / no GPU
  local need=$1 have name
  command -v nvidia-smi >/dev/null || { log "ERROR: nvidia-smi not found; not a GPU node?"; return 1; }
  have=$(driver_cuda_version)
  name=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n 1)
  log "GPU: $name | driver supports CUDA $have (need >= $need)"
  manifest_set "${MANIFEST_KEY:-$STAGE}" running "gpu=$name" "cuda=$have" || true
  if [[ -z "$have" ]]; then
    log "ERROR: cannot read the driver's CUDA version. nvidia-smi header:"; nvidia-smi 2>&1 | head -n 6 || true
    return 1
  fi
  [[ "$(printf '%s\n%s\n' "$need" "$have" | sort -V | head -n 1)" == "$need" ]] \
    || { log "ERROR: driver CUDA $have < required $need"; event ERROR "CUDA $have < $need"; return 1; }
}

check_packmol() {  # legacy Fortran packmol only: 20.15 <= version < 100
  local p v; p=$(command -v packmol) || { log "ERROR: packmol not on PATH"; return 1; }
  # packmol exits 171 when given no input: ignore its exit code, only read the banner
  v=$( { packmol < /dev/null 2>&1 || true; } | sed -n 's/.*Version[[:space:]]*\([0-9][0-9.]*\).*/\1/p' | head -n 1)
  log "packmol: $p version=$v"
  [[ -n "$v" ]] || { log "ERROR: could not read packmol version from banner"; return 1; }
  [[ "$(printf '%s\n%s\n' 20.15 "$v" | sort -V | head -n 1)" == "20.15" && "$(printf '%s\n%s\n' "$v" 100 | sort -V | head -n 1)" == "$v" && "$v" != "100" ]] \
    || { log "ERROR: packmol $v outside [20.15, 100)"; return 1; }
}

setup_wandb() {  # setup_wandb <name_suffix>: stable run id so a restart resumes the same W&B run
  export WANDB_MODE="${WANDB_MODE:-$(cfg wandb_mode)}"
  export WANDB_PROJECT="$(cfg wandb_project)"
  export WANDB_DIR="$RUN_ROOT/wandb"; mkdir -p "$WANDB_DIR"
  export WANDB_RUN_GROUP="$MOL_ID"
  export WANDB_JOB_TYPE="$STAGE"
  export WANDB_RUN_ID="${MOL_ID}_$1"
  export WANDB_NAME="${MOL_ID}_$1_${SLURM_JOB_ID:-local}"
  export WANDB_RESUME=allow
  export WANDB_DISABLE_CODE=true      # scalars only: never structures, trajectories or checkpoints
  export WANDB_SILENT=true
  if [[ "$WANDB_MODE" == "online" && ! -s "$HOME/.netrc" && -z "${WANDB_API_KEY:-}" ]]; then
    log "WARNING: no W&B credentials (run 'wandb login' once); the reporter fails soft"
  fi
}

# ---------------------------------------------------------------- resumable MD
# Runner exit codes: 0 = protocol finished; 75 = checkpoint written, more time needed (resubmit).
# Slurm sends USR1 300 s before the wall limit (#SBATCH --signal=B:USR1@300); we forward it to the runner.
run_resumable() {  # run_resumable <cmd...>  -> sets RUNNER_RC
  RUNNER_RC=0
  "$@" & local pid=$!
  RUNNER_PID=$pid
  trap 'log "USR1 received: runner asked to checkpoint and stop"; event WARN "USR1 (wall limit near)"; kill -USR1 "$pid" 2>/dev/null || true' USR1
  while true; do
    RUNNER_RC=0; wait "$pid" || RUNNER_RC=$?
    if (( RUNNER_RC > 128 )) && kill -0 "$pid" 2>/dev/null; then continue; fi
    break
  done
  trap - USR1
}

resubmit_self() {  # same array task, same partition/account/time, capped
  local n=${RESUBMITS:-0} max; max=$(cfg max_resubmits)
  if (( n >= max )); then log "ERROR: resubmit cap ($max) reached"; return 1; fi
  local script
  script=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -n 1)
  [[ -f "$script" ]] || { log "ERROR: cannot find own script ($script)"; return 1; }
  # Reuse the exact options the job was submitted with (submit_pipeline.py records them in MDWF_SBATCH_OPTS):
  # partition, account, cpus, mem, time, gres, signal. Without it, rebuild the essentials from the running job.
  local -a opts
  if [[ -n "${MDWF_SBATCH_OPTS:-}" ]]; then
    read -r -a opts <<< "$MDWF_SBATCH_OPTS"
  else
    log "WARNING: MDWF_SBATCH_OPTS not set; rebuilding options from the running job"
    local tl gres; tl=$(squeue -h -j "$SLURM_JOB_ID" -o %l | head -n 1)
    gres=$(scontrol show job "$SLURM_JOB_ID" | grep -oE 'TresPerNode=gres/[^ ,]*' | sed 's#TresPerNode=gres/##' | head -n 1 || true)
    opts=(--partition="$SLURM_JOB_PARTITION" --time="$tl" --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" --mem="${SLURM_MEM_PER_NODE:-4096}M")
    [[ -n "${SLURM_JOB_ACCOUNT:-}" ]] && opts+=(--account="$SLURM_JOB_ACCOUNT")
    [[ -n "$gres" ]] && opts+=(--gres="$gres")
  fi
  local new
  new=$(sbatch --parsable "${opts[@]}" --export=ALL,RESUBMITS=$((n+1)) --job-name="$SLURM_JOB_NAME" \
        ${SLURM_ARRAY_TASK_ID:+--array="$SLURM_ARRAY_TASK_ID"} "$script")
  log "resubmitted as job $new (resubmit $((n+1))/$max)"
  event INFO "resubmitted as $new"
  manifest_set "${MANIFEST_KEY:-$STAGE}" queued "resubmitted_as=$new"
}

finish_md() {  # finish_md : act on RUNNER_RC from run_resumable
  case "$RUNNER_RC" in
    0)  end_stage ;;
    3)  log "ERROR: equilibration did not converge by max_ns (see NOT_CONVERGED and events.jsonl); raise max_ns in the frozen protocol and resubmit to continue"
        return 3 ;;
    75) resubmit_self
        # Exit non-zero so 'afterok' dependants do NOT start on an unfinished run.
        # After the resubmitted job finishes, re-run scripts/submit_pipeline.py --phase rest to attach downstream stages.
        trap - ERR; exit 75 ;;
    *)  log "ERROR: runner exited with rc=$RUNNER_RC"; return "$RUNNER_RC" ;;
  esac
}
