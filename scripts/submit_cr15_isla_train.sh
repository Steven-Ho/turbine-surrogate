#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
raw="${CR15_DATA_ROOT:-$HOME/Dataset/CR15_stator_400_MAP_results}"
if [[ -n "${1:-}" && "$1" != -* ]]; then raw="$1"; shift; fi
prepared="${CR15_PREPARED:-$PWD/runs/cr15_prepared_v1}"
root="$PWD/runs/cr15_isla_train_$(date +%Y%m%d_%H%M%S)_$$"
tokens=16384
boundary_root="${CR15_ISLA_BOUNDARY_ROOT:-}"

for name in $(compgen -v CR15_); do unset "$name"; done
export CR15_PREPARED="$prepared" CR15_RUN_ROOT="$root" CR15_MODEL=ISLA CR15_SCALE=small
export CR15_GPUS_PER_NODE=8 CR15_BATCH_CASES=16 CR15_RESUME=0 CR15_AMP=off
export CR15_EPOCHS=400 CR15_PATIENCE=401 CR15_EPOCH_BUDGET=0 CR15_TRACK_VELOCITY=1

prepare=(sbatch --parsable --job-name=cr15_isla_boundaries
    --output=logs/cr15_isla_boundaries_%j.out --error=logs/cr15_isla_boundaries_%j.err
    scripts/slurm_cr15_isla_map_boundaries.sh --raw "$raw" --prepared "$prepared"
    --boundary-tokens "$tokens" --output "$root/boundaries")
if ((!dry_run)); then
    test -r "$prepared/summary.json"
    mkdir -p logs runs
    mkdir "$root"
fi
dependency=()
if [[ -n "$boundary_root" ]]; then
    boundary_root="$(realpath -m -- "$boundary_root")"
    if ((!dry_run)); then
        test -r "$boundary_root/summary.json"
        test -r "$boundary_root/patches.json"
        printf 'reused_boundaries\t%s\n' "$boundary_root" | tee "$root/jobs.tsv"
    fi
else
    boundary_root="$root/boundaries"
    if ((dry_run)); then
        prepare_job='<prepare-job-id>'
        printf '%q ' "${prepare[@]}"; printf '\n'
    else
        test -d "$raw"
        result=$("${prepare[@]}")
        prepare_job="${result%%;*}"
        [[ "$prepare_job" =~ ^[0-9]+$ ]]
        printf 'boundaries\t%s\n' "$result" | tee "$root/jobs.tsv"
    fi
    dependency=(--dependency="afterok:$prepare_job" --kill-on-invalid-dep=yes)
fi
train=(sbatch --parsable --exclusive --nodes=2 --ntasks=2 --ntasks-per-node=1
    --gres=gpu:8 --cpus-per-task=32 --mem=64G --time=08:00:00
    "${dependency[@]}" --export=ALL
    --job-name=cr15_isla_train --output=logs/cr15_isla_train_%j.out --error=logs/cr15_isla_train_%j.err
    scripts/slurm_cr15_train.sh --isla-backend portable --isla-boundary-root "$boundary_root"
    --isla-boundary-tokens "$tokens" --isla-chunk-pairs 262144
    --isla-train-queries 256 --isla-eval-queries 1024 --seed 42 "$@")
if ((dry_run)); then
    printf '%q ' "${train[@]}"; printf '\n'
else
    result=$("${train[@]}")
    printf 'train\t%s\n' "$result" | tee -a "$root/jobs.tsv"
fi
printf 'Run root %s\n' "$root"
