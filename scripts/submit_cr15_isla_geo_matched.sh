#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
if (($# != 1)); then
    echo 'Usage: bash scripts/submit_cr15_isla_geo_matched.sh [--dry-run] COMPLETED_MAP_BOUNDARIES' >&2
    exit 2
fi

boundary_root="$(realpath -m -- "$1")"
prepared="$(realpath -m -- "${CR15_PREPARED:-runs/cr15_prepared_v1}")"
root="$PWD/runs/cr15_isla_geo_matched_$(date +%Y%m%d_%H%M%S)_$$"
train_queries="${CR15_MATCH_TRAIN_QUERIES:-2048}"
eval_queries="${CR15_MATCH_EVAL_QUERIES:-4096}"
for cap in "$train_queries" "$eval_queries"; do
    [[ "$cap" =~ ^[1-9][0-9]*$ ]] || { echo 'Query caps must be positive integers' >&2; exit 2; }
done
for name in $(compgen -v CR15_); do unset "$name"; done
export CR15_PREPARED="$prepared" CR15_GPUS_PER_NODE=8 CR15_BATCH_CASES=16
export CR15_EPOCHS=400 CR15_PATIENCE=401 CR15_EPOCH_BUDGET=0 CR15_TRACK_VELOCITY=1
export CR15_LEARNING_RATE=0.001 CR15_BETA2=0.95 CR15_AMP=off

if ((!dry_run)); then
    test -r "$prepared/summary.json"
    test -r "$boundary_root/summary.json"
    test -r "$boundary_root/patches.json"
    mkdir -p logs runs
    mkdir "$root"
fi

submit() {
    local model="$1" scale="$2" slug="$3"
    shift 3
    export CR15_MODEL="$model" CR15_SCALE="$scale" CR15_RUN_ROOT="$root/$slug"
    local -a command=(sbatch --parsable --export=ALL --exclusive --nodes=2 --ntasks=2
        --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=32 --mem=64G --time=08:00:00
        --job-name="cr15_match_$slug" --output="logs/cr15_match_${slug}_%j.out"
        --error="logs/cr15_match_${slug}_%j.err" scripts/slurm_cr15_train.sh --seed 42 "$@")
    if ((dry_run)); then
        printf 'CR15_MODEL=%q CR15_SCALE=%q CR15_RUN_ROOT=%q ' "$model" "$scale" "$CR15_RUN_ROOT"
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        local job
        job=$("${command[@]}")
        printf '%s\t%s\n' "$slug" "$job" | tee -a "$root/jobs.tsv"
    fi
}

submit ISLA matched isla --isla-backend portable --isla-boundary-root "$boundary_root" \
    --isla-boundary-tokens 16384 --isla-chunk-pairs 262144 \
    --isla-train-queries "$train_queries" --isla-eval-queries "$eval_queries"
submit GeoTransolver base geo --geo-train-queries "$train_queries" --geo-eval-queries "$eval_queries"
printf 'Run root %s\n' "$root"
