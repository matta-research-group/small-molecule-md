#!/bin/bash -l
#SBATCH --job-name=prepare
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/prepare/%x_%A.out
#SBATCH --error=logs/prepare/%x_%A.err
#SBATCH --open-mode=append
# Stage 1 (one job per batch): preflight, side-chain truncation, stub dedupe.
# Writes $RUN_ROOT/batch/{stubs.tsv, stubs_unique.txt, stubs/<hash>.sdf} and mols/<ID>/prepare/OK for passing molecules.
# Needs: MDWF_ROOT and RUN_ROOT (set by submit_pipeline.py after you confirmed the folder). Optional SUBMIT_NEXT=1 runs --phase rest when done.
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"

begin_stage prepare "$RUN_ROOT/batch/prepare" "$RUN_ROOT/batch/manifest.json" prepare
activate_md_env
PROTOCOL_FILE="$INPUTS/molecules.csv"; write_protocol_resolved

python -m "$PKG.prepare" \
  --molecules "$INPUTS/molecules.csv" \
  --out "$RUN_ROOT/batch" \
  --mols-dir "$RUN_ROOT/mols"

[[ -s "$RUN_ROOT/batch/stubs.tsv" ]] || { log "ERROR: prepare wrote no stubs.tsv"; false; }
log "unique stubs: $(wc -l < "$RUN_ROOT/batch/stubs_unique.txt")  molecules passed: $(find "$RUN_ROOT/mols" -path '*/prepare/OK' | wc -l)"
end_stage

if [[ "${SUBMIT_NEXT:-0}" == "1" ]]; then
  log "submitting the remaining stages"
  cd "$SLURM_SUBMIT_DIR"
  python3 "$MDWF_ROOT/scripts/submit_pipeline.py" --phase rest --run-root "$RUN_ROOT" --yes \
    || log "WARNING: automatic submission of the remaining stages failed: run --phase rest by hand"   # prepare itself is DONE
fi
