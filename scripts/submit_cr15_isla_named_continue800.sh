#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

dry_run=0
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=1
    shift
fi
if (($# < 1 || $# > 2)); then
    echo 'Usage: bash scripts/submit_cr15_isla_named_continue800.sh [--dry-run] RUN_ROOT [BOUNDARY_ROOT]' >&2
    exit 2
fi

absolute_path() {
    python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$1"
}

run_root="$(absolute_path "$1")"
boundary_root="$(absolute_path "${2:-$run_root/boundaries}")"
prepared="$(absolute_path "${CR15_PREPARED:-runs/cr15_prepared_v1}")"
walltime="${CR15_ISLA_NAMED_TIME:-24:00:00}"
theta="${CR15_ISLA_TREE_THETA:-0}"

if ((!dry_run)); then
    for required in "$prepared/splits.json" "$boundary_root/summary.json" "$boundary_root/patches.json" \
        "$run_root/matched/ISLA/last.pt" "$run_root/base64/ISLA/last.pt"; do
        if [[ ! -r "$required" ]]; then
            printf 'Missing or unreadable: %s\n' "$required" >&2
            exit 1
        fi
    done
    mkdir -p logs
fi

for name in $(compgen -v CR15_); do unset "$name"; done
export CR15_MODEL=ISLA CR15_PREPARED="$prepared" CR15_GPUS_PER_NODE=8 CR15_BATCH_CASES=16
export CR15_EPOCHS=800 CR15_EPOCH_BUDGET=0 CR15_PATIENCE=801 CR15_RESUME=1
export CR15_LEARNING_RATE=0.001 CR15_BETA2=0.95 CR15_AMP=off CR15_TRACK_VELOCITY=1

for scale in matched base64; do
    export CR15_SCALE="$scale" CR15_RUN_ROOT="$run_root/$scale"
    command=(sbatch --parsable --export=ALL --exclusive --nodes=2 --ntasks=2
        --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=32 --mem=64G --time="$walltime"
        --job-name="cr15_isla_800_$scale"
        --output="logs/cr15_isla_800_${scale}_%j.out"
        --error="logs/cr15_isla_800_${scale}_%j.err"
        scripts/slurm_cr15_train.sh
        --isla-backend portable --isla-boundary-root "$boundary_root"
        --isla-boundary-tokens 200000 --isla-chunk-pairs 262144
        --isla-train-queries 2048 --isla-eval-queries 4096 --seed 42 --isla-tree-theta "$theta")
    if ((dry_run)); then
        printf 'CR15_SCALE=%q CR15_RUN_ROOT=%q CR15_PREPARED=%q CR15_EPOCHS=%q CR15_RESUME=%q ' \
            "$CR15_SCALE" "$CR15_RUN_ROOT" "$CR15_PREPARED" "$CR15_EPOCHS" "$CR15_RESUME"
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        job=$("${command[@]}")
        printf '%s\t%s\n' "$scale" "$job"
        printf '%s\t%s\n' "$scale" "$job" >> "$run_root/continue800_jobs.tsv"
    fi
done
