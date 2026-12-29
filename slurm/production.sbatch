#!/bin/bash -l
#SBATCH --job-name=production
#SBATCH --partition=biomed_a100_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/production/%x_%A_%a.out
#SBATCH --error=logs/production/%x_%A_%a.err
#SBATCH --open-mode=append
# Stage 6 (one task per molecule x replica): from decorrelated snapshot r of the hot stage:
# velocities redrawn at T_hot -> NPT cool T_hot->300 K at 10 K/ns -> NPT 300 K 1 bar equilibration -> NPT 300 K production.
# Array index n (1-based) -> molecule line (n-1)//R + 1, replica (n-1)%R + 1, with R = N_REPLICAS.
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"

R=${N_REPLICAS:?N_REPLICAS not set (submit_pipeline.py exports it)}
IDX=$(( SLURM_ARRAY_TASK_ID - 1 ))
LINE=$(( IDX / R + 1 ))
REP=$(( IDX % R + 1 ))
ID=$(sed -n "${LINE}p" "$RUN_ROOT/batch/ids.txt")
[[ -n "$ID" ]] || { echo "ERROR: no molecule for array index $SLURM_ARRAY_TASK_ID (R=$R)" >&2; exit 2; }

begin_mol_stage production "$ID" "$REP"
require_done "$MOL_DIR/anneal" "anneal"
SNAP="$MOL_DIR/anneal/snapshots/snapshot_r${REP}.xml"
[[ -s "$SNAP" ]] || { log "ERROR: snapshot $SNAP missing"; false; }

activate_md_env
check_cuda_min "$(cfg md_min_cuda)"
PROTOCOL_FILE="$INPUTS/protocols/production.yaml"
[[ -f "$PROTOCOL_FILE" ]] || { log "ERROR: $PROTOCOL_FILE missing"; false; }
write_protocol_resolved
setup_wandb "r${REP}"

OUT="$MOL_DIR/production_r${REP}"
if [[ -f "$OUT/state.xml" || -f "$OUT/state.chk" ]]; then log "restart files found: the runner resumes from them"; event INFO "resuming"; fi

run_resumable python -m "$PKG.md.runner" \
  --stage production \
  --id "$ID" \
  --replica "$REP" \
  --build-dir "$MOL_DIR/build" \
  --pack-dir "$MOL_DIR/pack" \
  --start-state "$SNAP" \
  --protocol "$PROTOCOL_FILE" \
  --out "$OUT" \
  --platform CUDA --precision mixed \
  --csv-log "$OUT/log.csv"
finish_md
