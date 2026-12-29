#!/bin/bash -l
#SBATCH --job-name=qc
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/qc/%x_%A.out
#SBATCH --error=logs/qc/%x_%A.err
#SBATCH --open-mode=append
# Stage 7 (one per batch): collect checks and summaries over all molecules (density plateau, replica spread,
# stereo dihedrals, orientational order, simulated Tg from the cooling curve). Reads files only.
# The marker is rewritten each run, so it can be re-run after more production finishes.
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"

MOL_ID=""
rm -f "$RUN_ROOT/batch/qc/DONE"
begin_stage qc "$RUN_ROOT/batch/qc" "$RUN_ROOT/batch/manifest.json" qc
activate_md_env
write_protocol_resolved

python -m "$PKG.qc" --run-root "$RUN_ROOT" --out "$RUN_ROOT/batch/qc"
[[ -s "$RUN_ROOT/batch/qc/qc_summary.csv" ]] || { log "ERROR: qc wrote no qc_summary.csv"; false; }
end_stage
