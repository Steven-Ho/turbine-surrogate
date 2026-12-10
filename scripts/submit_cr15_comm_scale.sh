#!/bin/bash
# Compare actual CR15 DDP collectives at a fixed global case batch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
  echo "Usage: bash scripts/submit_cr15_comm_scale.sh [--dry-run] [nodes ...]"
}
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
if [[ "${1:-}" == --help ]]; then usage; exit 0; fi
nodes=("$@")
if ((${#nodes[@]} == 0)); then nodes=(2 12); fi
for count in "${nodes[@]}"; do
  if [[ ! "$count" =~ ^([1-9]|1[0-2])$ ]]; then usage >&2; exit 2; fi
done

prepared="${CR15_PREPARED:-$PWD/runs/cr15_prepared_v1}"
root="$PWD/runs/cr15_comm_scale_$(date +%Y%m%d_%H%M%S)_$$"
if (( !dry_run )); then
  test -r "$prepared/summary.json"
  mkdir -p logs
  mkdir "$root"
fi

# Keep ambient runtime/network settings. Remove training overrides from old jobs.
for name in $(compgen -v CR15_); do unset "$name"; done
export CR15_PREPARED="$prepared" CR15_MODEL=GeoTransolver CR15_SCALE=base CR15_AMP=bf16
export CR15_GPUS_PER_NODE=8 CR15_BATCH_CASES=96
export CR15_EPOCHS=400 CR15_PATIENCE=401 CR15_EPOCH_BUDGET=8
export CR15_POINT_TYPES=1 CR15_LOSS_MODE=regional
export CR15_REGION_WEIGHTS='1 0.1 0.1 0.1 0.01' CR15_FIELD_WEIGHTS='2 2 2 1 1'
export CR15_LEARNING_RATE=0.001 CR15_BETA2=.95
export CR15_STABILITY_LOGGING=1 CR15_TRACK_VELOCITY=1
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"

for count in "${nodes[@]}"; do
  label="cr15_comm_${count}n"
  export CR15_RUN_ROOT="$root/${count}n"
  command=(sbatch --parsable --exclusive --nodes="$count" --ntasks="$count"
    --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=32 --mem=64G --time=02:00:00
    --job-name="$label" --output="logs/${label}_%j.out" --error="logs/${label}_%j.err"
    --export=ALL scripts/slurm_cr15_train.sh --seed 42)
  if ((dry_run)); then
    printf 'nodes=%s ranks=%s batch=%s epoch_budget=%s run_root=%s\n' \
      "$count" "$((count * CR15_GPUS_PER_NODE))" "$CR15_BATCH_CASES" "$CR15_EPOCH_BUDGET" "$CR15_RUN_ROOT"
    printf '%q ' "${command[@]}"; printf '\n'
  else
    job=$("${command[@]}")
    printf '%s\t%s\n' "$count" "$job" | tee -a "$root/jobs.tsv"
  fi
done
printf 'Run root %s\n' "$root"
