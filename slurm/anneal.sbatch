#!/bin/bash -l
#SBATCH --job-name=anneal
#SBATCH --partition=biomed_a100_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/anneal/%x_%A_%a.out
#SBATCH --error=logs/anneal/%x_%A_%a.err
#SBATCH --open-mode=append
# Stage 5 (hot stage, ONE per molecule): minimise -> NVT heat 300K->T_hot -> NPT T_hot 100 bar (compression)
# -> NPT T_hot 1 bar (density plateau). Then it extracts the decorrelated snapshots used by the replicas.
# OpenMM, 1 fs, no constraints, LangevinMiddle + MonteCarloBarostat. Protocol = YAML list of segments.
# Restart-safe: .chk + XML State, USR1 (wall limit near) -> checkpoint -> exit 75 -> resubmit.
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"

ID=$(mol_from_index)
begin_mol_stage anneal "$ID"
require_done "$MOL_DIR/pack" "pack"

activate_md_env
check_cuda_min "$(cfg md_min_cuda)"
PROTOCOL_FILE="$INPUTS/protocols/anneal.yaml"
[[ -f "$PROTOCOL_FILE" ]] || { log "ERROR: $PROTOCOL_FILE missing"; false; }
write_protocol_resolved
setup_wandb anneal

OUT="$MOL_DIR/anneal"
if [[ -f "$OUT/state.xml" || -f "$OUT/state.chk" ]]; then log "restart files found: the runner resumes from them"; event INFO "resuming"; fi

run_resumable python -m "$PKG.md.runner" \
  --stage anneal \
  --id "$ID" \
  --build-dir "$MOL_DIR/build" \
  --pack-dir "$MOL_DIR/pack" \
  --protocol "$PROTOCOL_FILE" \
  --out "$OUT" \
  --platform CUDA --precision mixed \
  --n-snapshots "${N_SNAPSHOT_POOL:?N_SNAPSHOT_POOL not set}" \
  --csv-log "$OUT/log.csv"
finish_md
