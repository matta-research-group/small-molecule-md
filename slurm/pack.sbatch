#!/bin/bash -l
#SBATCH --job-name=pack
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/pack/%x_%A_%a.out
#SBATCH --error=logs/pack/%x_%A_%a.err
#SBATCH --open-mode=append
# Stage 4: packmol a dilute box (default N=100, 0.1 g/cm3, UNIT_CUBE, PBC packing). Array index = line in batch/ids.txt.
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"

ID=$(mol_from_index)
begin_mol_stage pack "$ID"
require_done "$MOL_DIR/build" "build"

activate_md_env
check_packmol          # legacy Fortran packmol only: 20.15 <= v < 100 (conda-forge >=100 is the Julia rewrite)
PROTOCOL_FILE="$INPUTS/pack.yaml"; write_protocol_resolved
OUT="$MOL_DIR/pack"

python -m "$PKG.pack" \
  --id "$ID" \
  --build-dir "$MOL_DIR/build" \
  --config "$PROTOCOL_FILE" \
  --out "$OUT"
# Expected: packed.pdb topology.json packmol_input.txt packmol.log box_meta.yaml
# Checks inside the module: 'Success!', min intermolecular distance with PBC, density == target,
# one minimisation with finite energy/forces, box edge > longest conformer dimension + cutoff (else flag and raise N).

for f in packed.pdb system.xml topology.json conformer.sdf packmol_input.txt packmol.log box_meta.yaml; do
  [[ -s "$OUT/$f" ]] || { log "ERROR: missing pack output $f"; false; }
done
grep -q 'Success!' "$OUT/packmol.log" || { log "ERROR: packmol did not report Success!"; false; }
end_stage
