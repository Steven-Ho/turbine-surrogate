#!/bin/bash
# Submit matched CR15 neighbor comparisons with a shared cosine schedule.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
if (($#)); then echo 'Usage: bash scripts/submit_cr15_geo_neighbors_cosine.sh [--dry-run]' >&2; exit 2; fi

prepared="${CR15_PREPARED:-$PWD/runs/cr15_prepared_v1}"
root="$PWD/runs/cr15_geo_neighbors_cosine_$(date +%Y%m%d_%H%M%S)_$$"
export TURBINE_GEO_WARP_CPU_LIBRARY="${TURBINE_GEO_WARP_CPU_LIBRARY:-$PWD/runs/cr15_warp_cpu/libwarp_cpu.so}"
if ((!dry_run)); then
  test -r "$prepared/summary.json"
  test -r "$TURBINE_GEO_WARP_CPU_LIBRARY"
  mkdir -p logs "$PWD/runs"
  mkdir "$root"
fi

for name in $(compgen -v CR15_); do unset "$name"; done
export CR15_PREPARED="$prepared" CR15_MODEL=GeoTransolver CR15_SCALE=base CR15_AMP=bf16
export CR15_GPUS_PER_NODE=8 CR15_BATCH_CASES=16 CR15_RESUME=0
export CR15_EPOCHS=800 CR15_PATIENCE=801 CR15_EPOCH_BUDGET=0
export CR15_LEARNING_RATE=0.001 CR15_BETA2=.95
export CR15_LR_PATIENCE=20 CR15_LR_THRESHOLD=0.001 CR15_LR_COOLDOWN=5
export CR15_POINT_TYPES=1 CR15_LOSS_MODE=regional
export CR15_REGION_WEIGHTS='1 0.1 0.1 0.1 0.01' CR15_FIELD_WEIGHTS='2 2 2 1 1'
export CR15_TRACK_VELOCITY=1 CR15_STABILITY_LOGGING=1

for arm in nearest stratified warp-cpu; do
  label="cr15_neighbors_cosine_$arm"
  export CR15_NEIGHBOR_POLICY="$arm"
  export CR15_RUN_ROOT="$root/$arm"
  command=(sbatch --parsable --exclusive --nodes=2 --ntasks=2 --ntasks-per-node=1
    --gres=gpu:8 --cpus-per-task=32 --mem=64G --time=08:00:00 --export=ALL
    --job-name="$label" --output="logs/${label}_%j.out" --error="logs/${label}_%j.err"
    scripts/slurm_cr15_train.sh --seed 42 --lr-schedule cosine --min-lr 1e-6)
  if ((dry_run)); then
    printf 'arm=%s epochs=%s policy=%s run_root=%s\n' "$arm" "$CR15_EPOCHS" "$CR15_NEIGHBOR_POLICY" "$CR15_RUN_ROOT"
    printf '%q ' "${command[@]}"; printf '\n'
  else
    job=$("${command[@]}")
    printf '%s\t%s\n' "$arm" "$job" | tee -a "$root/jobs.tsv"
  fi
done
printf 'Run root %s\n' "$root"
