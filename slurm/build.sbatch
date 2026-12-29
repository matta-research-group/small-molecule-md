#!/bin/bash -l
#SBATCH --job-name=build
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/build/%x_%A_%a.out
#SBATCH --error=logs/build/%x_%A_%a.err
#SBATCH --open-mode=append
# Stage 3: transfer presto parameters to the FULL molecule (array index = line in batch/ids.txt).
# Needs the fit of this molecule's stub. Fails if any verification fails (see section 3 of the workflow).
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"

ID=$(mol_from_index)
begin_mol_stage build "$ID"

[[ -f "$MOL_DIR/prepare/OK" ]] || { log "ERROR: $ID did not pass prepare"; false; }
STUB=$(awk -F'\t' -v id="$ID" '$1==id {print $2}' "$RUN_ROOT/batch/stubs.tsv")
[[ -n "$STUB" ]] || { log "ERROR: no stub recorded for $ID"; false; }
FIT_DIR="$RUN_ROOT/presto/$STUB"
require_done "$FIT_DIR" "presto_fit($STUB)"

activate_md_env
write_protocol_resolved
OUT="$MOL_DIR/build"

python -m "$PKG.build" \
  --id "$ID" \
  --smiles-csv "$INPUTS/molecules.csv" \
  --fit-dir "$FIT_DIR" \
  --out "$OUT"
# Expected from the module: <ID>.offxml (Sage + appended <letter>-xfer-<n> terms + whole-molecule
# AshGC LibraryCharges), <ID>.sdf, <ID>.json, <ID>_coverage.json. It must itself fail on: core/junction terms
# without xfer ids, precedence leaks, energy cross-check, 100 ps gas-phase NaN/stereo check, and the
# negative control (bespoke_ff on the full molecule must give ZERO bespoke matches).

for f in "$OUT/$ID.offxml" "$OUT/$ID.sdf" "$OUT/$ID.json" "$OUT/${ID}_coverage.json" "$OUT/restraints.json"; do
  [[ -s "$f" ]] || { log "ERROR: missing build output $f"; false; }
done
end_stage
