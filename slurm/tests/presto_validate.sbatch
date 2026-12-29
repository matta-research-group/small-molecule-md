#!/bin/bash -l
#SBATCH --job-name=presto_validate
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/presto_validate/%x_%j.out
#SBATCH --error=logs/presto_validate/%x_%j.err
# Builds and validates presto's workflow_settings.yaml for every unique stub, WITHOUT training (CPU node).
# Catches settings / input problems before GPU time is spent. Submit from the run folder:
#   sbatch --export=ALL,MDWF_ROOT=<repo>,RUN_ROOT=$PWD <repo>/slurm/tests/presto_validate.sbatch
source "${MDWF_ROOT:?MDWF_ROOT not set}/slurm/common.sh"

MOL_ID=""
rm -f "$RUN_ROOT/batch/presto_validate/DONE"
begin_stage presto_validate "$RUN_ROOT/batch/presto_validate" "$RUN_ROOT/batch/manifest.json" presto_validate
require_done "$RUN_ROOT/batch/prepare" "prepare"

PRESTO_DIR=$(cfg presto_dir)
export PATH="$(cfg envs_root)/pixi_home/bin:$PATH" PIXI_CACHE_DIR="$(cfg envs_root)/pixi_cache"
# CPU node: no driver, so pixi refuses the CUDA env ("unsupported-platform"). With --frozen nothing is installed or
# re-solved; the override only skips pixi's virtual-package check for this settings-only run. Real fits (GPU) never set it.
export CONDA_OVERRIDE_CUDA=12.9
while read -r STUB; do
  [[ -n "$STUB" ]] || continue
  OUT="$STAGE_DIR/$STUB"
  rm -rf -- "${OUT:?}/settings_check"     # only this job's own scratch output
  mkdir -p "$OUT"
  log "validating presto settings for stub $STUB"
  pixi run --manifest-path "$PRESTO_DIR/pyproject.toml" --environment default --frozen \
    python -m "$PKG.presto_job" --stub-sdf "$RUN_ROOT/batch/stubs/$STUB.sdf" \
      --out "$OUT/settings_check" --report "$OUT/validate_report.json" --device cpu --validate-only
  [[ -s "$OUT/settings_check/workflow_settings.yaml" ]] || { log "ERROR: no workflow_settings.yaml for $STUB"; false; }
done < "$RUN_ROOT/batch/stubs_unique.txt"
end_stage
