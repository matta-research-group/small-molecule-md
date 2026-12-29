#!/bin/bash -l
#SBATCH --job-name=presto_fit
#SBATCH --partition=biomed_a100_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/presto_fit/%x_%A_%a.out
#SBATCH --error=logs/presto_fit/%x_%A_%a.err
#SBATCH --open-mode=append
# Stage 2: one presto fit per UNIQUE stub (array index = line in batch/stubs_unique.txt).
# presto 0.9.0 in its own pixi env (never in the MD env). Never run on interruptible_gpu.
# --time is a placeholder until the pilot (submit_pipeline.py --pilot) has measured the wall time.
# REPORT_ONLY=1 (CPU is fine): no fit; rebuild fit_report.json and the hand-over files from an existing presto_out.
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"

STUB=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$RUN_ROOT/batch/stubs_unique.txt")
[[ -n "$STUB" ]] || { echo "ERROR: no stub for index ${SLURM_ARRAY_TASK_ID}" >&2; exit 2; }
FIT_DIR="$RUN_ROOT/presto/$STUB"
MOL_ID="stub_$STUB"

begin_stage presto_fit "$FIT_DIR" "$FIT_DIR/manifest.json" presto_fit "$MOL_ID"

case "$SLURM_JOB_PARTITION" in interruptible*) log "ERROR: presto must not run on $SLURM_JOB_PARTITION"; false ;; esac

PRESTO_DIR=$(cfg presto_dir)
export PATH="$(cfg envs_root)/pixi_home/bin:$PATH"; export PIXI_CACHE_DIR="$(cfg envs_root)/pixi_cache"
command -v pixi >/dev/null || { log "ERROR: pixi not found (run envs/install_envs.sh)"; false; }
[[ -f "$PRESTO_DIR/pixi.lock" ]] || { log "ERROR: no presto checkout at $PRESTO_DIR"; false; }

if [[ "${REPORT_ONLY:-0}" == "1" ]]; then
  log "REPORT_ONLY: using the existing fit in $FIT_DIR/presto_out (no GPU needed)"
  export CONDA_OVERRIDE_CUDA=12.9   # only lets pixi open the env on a CPU node; nothing is installed (--frozen)
else
  check_cuda_min "$(cfg presto_min_cuda)"
  unset CONDA_OVERRIDE_CUDA   # must NOT be set for the CUDA 12.9 env
fi

# reproducibility: record presto commit and lock hash
{
  echo "presto_commit: $(git -C "$PRESTO_DIR" rev-parse HEAD)"
  echo "pixi_lock_sha256: $(sha256sum "$PRESTO_DIR/pixi.lock" | cut -d' ' -f1)"
} > "$FIT_DIR/versions.txt"
cat "$FIT_DIR/versions.txt"
write_protocol_resolved

# presto 0.9.0 refuses to start if output_dir holds output: always use a fresh dir
OUT="$FIT_DIR/presto_out"
REPORT_FLAG=()
if [[ "${REPORT_ONLY:-0}" == "1" ]]; then
  [[ -s "$OUT/training_iteration_2/bespoke_ff.offxml" ]] || { log "ERROR: REPORT_ONLY but no finished fit in $OUT"; false; }
  REPORT_FLAG=(--report-only --device cpu)
elif [[ -e "$OUT" ]]; then
  log "stale $OUT from an earlier attempt: moving aside to $OUT.old.$SLURM_JOB_ID"
  mv "$OUT" "$OUT.old.$SLURM_JOB_ID"
fi

# The wrapper writes workflow_settings.yaml (aimnet2 pinned in sampling/test/MSM, AshGC charges,
# max_extend_distance -1, 500 K metadynamics sampling, n_iterations 2, cuda) and calls presto.
pixi run --manifest-path "$PRESTO_DIR/pyproject.toml" --environment default --frozen \
  python -m "$PKG.presto_job" \
    --stub-sdf "$RUN_ROOT/batch/stubs/$STUB.sdf" \
    --out "$OUT" \
    --report "$FIT_DIR/fit_report.json" "${REPORT_FLAG[@]}"

# hand-over artefacts must exist, otherwise this is not a finished fit
for f in "$OUT/training_iteration_2/bespoke_ff.offxml" "$OUT/workflow_settings.yaml" "$FIT_DIR/fit_report.json"; do
  [[ -s "$f" ]] || { log "ERROR: missing hand-over file $f"; false; }
done
cp "$OUT/training_iteration_2/bespoke_ff.offxml" "$FIT_DIR/bespoke_ff.offxml"
cp "$OUT/workflow_settings.yaml" "$FIT_DIR/workflow_settings.yaml"
cp "$RUN_ROOT/batch/stubs/$STUB.sdf" "$FIT_DIR/stub.sdf"
nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$FIT_DIR/gpu_mem_end.txt" || true
end_stage
