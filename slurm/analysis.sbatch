#!/bin/bash -l
#SBATCH --job-name=analysis
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/analysis/%x_%A_%a.out
#SBATCH --error=logs/analysis/%x_%A_%a.err
#SBATCH --open-mode=append
# Offline analysis of one molecule x replica (array index n -> molecule line (n-1)//R+1, replica (n-1)%R+1):
#   1. aggregation analysis of the 300 K production segment, every 50 ps (mdwf.analysis.run)
#   2. Tg per molecule from the cooling segment (UMAP + clustering, Turney & Matta; mdwf.analysis.tg_umap)
# Runs in the analysis env (paths.yaml analysis_env: MDAnalysis + distopia + umap-learn + scikit-learn + pwlf).
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"

R=${N_REPLICAS:-1}
IDX=$(( SLURM_ARRAY_TASK_ID - 1 )); LINE=$(( IDX / R + 1 )); REP=$(( IDX % R + 1 ))
ID=$(sed -n "${LINE}p" "$RUN_ROOT/batch/ids.txt")
[[ -n "$ID" ]] || { echo "ERROR: no molecule for array index $SLURM_ARRAY_TASK_ID" >&2; exit 2; }

begin_mol_stage analysis "$ID" "$REP"
require_done "$MOL_DIR/production_r${REP}" "production_r${REP}"

export MAMBA_ROOT_PREFIX=$(cfg mamba_root)
eval "$(micromamba shell hook -s bash)"
micromamba activate "$(cfg analysis_env)"
log "env: $CONDA_PREFIX"
PROTOCOL_FILE="$MDWF_ROOT/config/analysis.yaml"; write_protocol_resolved
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export WANDB_PROJECT="$(cfg wandb_project)" WANDB_DIR="$RUN_ROOT/wandb"; mkdir -p "$WANDB_DIR"

python -m "$PKG.analysis.run" --id "$ID" --replica "$REP" --mol-dir "$MOL_DIR" --out "$STAGE_DIR" \
  --config "$MDWF_ROOT/config/analysis.yaml"
python -m "$PKG.analysis.tg_umap" --id "$ID" --replica "$REP" --mol-dir "$MOL_DIR" --out "$STAGE_DIR"

for f in summary.json rdf_summary.json series.csv tg_summary.json tg_umap.csv; do
  [[ -s "$STAGE_DIR/$f" ]] || { log "ERROR: missing analysis output $f"; false; }
done
end_stage
