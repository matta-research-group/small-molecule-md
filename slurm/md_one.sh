#!/bin/bash
# One molecule's MD stage (anneal | production) inside a group job (slurm/md_group.sbatch). Not submitted itself.
#   bash slurm/md_one.sh anneal <ID>
#   bash slurm/md_one.sh production <ID> <replica>
# Exit: 0 done (or already DONE), 75 checkpointed for resubmission (the group job resubmits), other = FAILED marker.
# Several of these share one GPU (CUDA_VISIBLE_DEVICES from the group job).
trap 'EARLY_USR1=1' USR1   # a USR1 before the runner starts must not kill this shell
source "${MDWF_ROOT:?MDWF_ROOT not set}/slurm/common.sh"

STAGE_NAME=${1:?stage}; ID=${2:?molecule id}; REP=${3:-1}
case "$STAGE_NAME" in
  anneal)
    begin_mol_stage anneal "$ID"
    require_done "$MOL_DIR/pack" "pack"
    PROTOCOL_FILE="$INPUTS/protocols/anneal.yaml"; OUT="$MOL_DIR/anneal"
    EXTRA=(--n-snapshots "${N_SNAPSHOT_POOL:?N_SNAPSHOT_POOL not set}"); WB_SUFFIX=anneal ;;
  production)
    begin_mol_stage production "$ID" "$REP"
    require_done "$MOL_DIR/anneal" "anneal"
    SNAP="$MOL_DIR/anneal/snapshots/snapshot_r${REP}.xml"
    [[ -s "$SNAP" ]] || { log "ERROR: snapshot $SNAP missing"; false; }
    PROTOCOL_FILE="$INPUTS/protocols/production.yaml"; OUT="$MOL_DIR/production_r${REP}"
    EXTRA=(--replica "$REP" --start-state "$SNAP"); WB_SUFFIX="r${REP}" ;;
  *) echo "unknown stage $STAGE_NAME" >&2; exit 2 ;;
esac

activate_md_env
check_cuda_min "$(cfg md_min_cuda)"
[[ -f "$PROTOCOL_FILE" ]] || { log "ERROR: $PROTOCOL_FILE missing"; false; }
write_protocol_resolved
setup_wandb "$WB_SUFFIX"
manifest_set "$MANIFEST_KEY" running "group_job=${SLURM_JOB_ID:-}" "gpu_shared_by=${GROUP_IDS:-}"
if [[ -f "$OUT/state.xml" ]]; then log "restart files found: the runner resumes from them"; event INFO "resuming"; fi

export OPENMM_CPU_THREADS="${MD_THREADS_PER_MOLECULE:-4}" OMP_NUM_THREADS="${MD_THREADS_PER_MOLECULE:-4}"
run_resumable python -m "$PKG.md.runner" --stage "$STAGE_NAME" --id "$ID" \
  --build-dir "$MOL_DIR/build" --pack-dir "$MOL_DIR/pack" --protocol "$PROTOCOL_FILE" --out "$OUT" \
  --platform CUDA --precision mixed "${EXTRA[@]}"
case "$RUNNER_RC" in
  0)  end_stage; exit 0 ;;
  75) manifest_set "$MANIFEST_KEY" queued "reason=wall time; group job resubmits"; trap - ERR; exit 75 ;;
  3)  log "ERROR: equilibration did not converge by max_ns (see NOT_CONVERGED, events.jsonl)"; false ;;
  *)  log "ERROR: runner exited with rc=$RUNNER_RC"; false ;;
esac
