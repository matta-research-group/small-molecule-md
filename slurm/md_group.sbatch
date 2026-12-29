#!/bin/bash -l
#SBATCH --job-name=md_group
#SBATCH --partition=biomed_a100_gpu,matta_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/md_group/%x_%A_%a.out
#SBATCH --error=logs/md_group/%x_%A_%a.err
#SBATCH --open-mode=append
# Default MD mode: the molecules of one stub group (up to md_group_size, e.g. the 3 side-chain variants of a core)
# share ONE GPU, one runner process each. Array index -> line of batch/md_groups.txt (anneal) or
# (group, replica) = ((n-1)//R + 1, (n-1)%R + 1) (production). MD_STAGE = anneal | production.
# Each molecule keeps its own DONE/FAILED markers, manifest, logs and checkpoints (slurm/md_one.sh);
# a failing molecule does not stop the others. USR1 (wall limit near) is forwarded to every runner; if any
# molecule checkpointed for more time, the whole group job resubmits once (finished molecules are skipped).
source "${MDWF_ROOT:?MDWF_ROOT not set; submit with scripts/submit_pipeline.py}/slurm/common.sh"
set +e   # this shell only supervises the children; their failures are collected below

STAGE="md_group_${MD_STAGE:?MD_STAGE not set}"
R=${N_REPLICAS:-1}
if [[ "$MD_STAGE" == production ]]; then
  IDX=$(( SLURM_ARRAY_TASK_ID - 1 )); G=$(( IDX / R + 1 )); REP=$(( IDX % R + 1 ))
else
  G=$SLURM_ARRAY_TASK_ID; REP=1
fi
LINE=$(sed -n "${G}p" "$RUN_ROOT/batch/md_groups.txt")
[[ -n "$LINE" ]] || { echo "ERROR: no group on line $G of batch/md_groups.txt" >&2; exit 2; }
IFS=',' read -r -a IDS <<< "$LINE"
export GROUP_IDS="$LINE" MD_THREADS_PER_MOLECULE=$(( ${SLURM_CPUS_PER_TASK:-12} / ${#IDS[@]} ))
log "group $G ($MD_STAGE, replica $REP): ${IDS[*]} on GPU ${CUDA_VISIBLE_DEVICES:-?} node ${SLURMD_NODENAME:-?}"

LOGDIR="${SLURM_SUBMIT_DIR:-.}/logs/md_group"; mkdir -p "$LOGDIR"
PIDS=()
for id in "${IDS[@]}"; do
  bash "$MDWF_ROOT/slurm/md_one.sh" "$MD_STAGE" "$id" "$REP" \
    >> "$LOGDIR/${MD_STAGE}_${id}_r${REP}.log" 2>&1 &
  PIDS+=($!)
  sleep 5   # stagger context creation on the shared GPU
done
trap 'log "USR1: forwarding to ${#PIDS[@]} runners"; for p in "${PIDS[@]}"; do kill -USR1 "$p" 2>/dev/null; done' USR1

RCS=()
for i in "${!PIDS[@]}"; do
  p=${PIDS[$i]}
  while true; do
    wait "$p"; rc=$?
    if (( rc > 128 )) && kill -0 "$p" 2>/dev/null; then continue; fi   # wait interrupted by USR1
    break
  done
  RCS+=("$rc")
  log "${IDS[$i]}: exit $rc"
done
trap - USR1

if [[ " ${RCS[*]} " == *" 75 "* ]]; then
  resubmit_self || { log "ERROR: resubmit failed or cap reached"; exit 1; }
  exit 75   # dependants (afterok) must not start on unfinished molecules
fi
for rc in "${RCS[@]}"; do [[ "$rc" == 0 ]] || { log "group finished with failures: ${RCS[*]}"; exit 1; }; done
log "group finished: all molecules done"
exit 0
