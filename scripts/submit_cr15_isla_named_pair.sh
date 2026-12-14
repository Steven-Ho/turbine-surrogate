#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
if (($# != 1)); then
    echo 'Usage: bash scripts/submit_cr15_isla_named_pair.sh [--dry-run] NATIVE_VTP_ROOT' >&2
    exit 2
fi
surfaces=$(realpath -m -- "$1")
prepared=$(realpath -m -- "${CR15_PREPARED:-runs/cr15_prepared_v1}")
walltime="${CR15_ISLA_NAMED_TIME:-24:00:00}"
root="$PWD/runs/cr15_isla_named_$(date +%Y%m%d_%H%M%S)_$$"
tokens=200000
for name in $(compgen -v CR15_); do unset "$name"; done
export CR15_PREPARED="$prepared" CR15_MODEL=ISLA CR15_BATCH_CASES=16 CR15_GPUS_PER_NODE=8
export CR15_LEARNING_RATE=0.001 CR15_BETA2=0.95 CR15_AMP=off CR15_TRACK_VELOCITY=1
export CR15_EPOCHS=400 CR15_PATIENCE=401 CR15_EPOCH_BUDGET=0

submit() {
    local label="$1" job
    shift
    if ((dry_run)); then
        printf '%q ' "$@"
        printf '\n'
    else
        job=$("$@")
        printf '%s\t%s\n' "$label" "$job" >> "$root/jobs.tsv"
        printf '%s\t%s\n' "$label" "$job" >&2
        printf '%s\n' "${job%%;*}"
    fi
}

if ((!dry_run)); then
    test -r "$prepared/splits.json"
    test -d "$surfaces"
    mkdir -p logs runs
    mkdir "$root"
fi
prepare=(sbatch --parsable --job-name=cr15_isla_named_boundaries
    --output=logs/cr15_isla_named_boundaries_%j.out --error=logs/cr15_isla_named_boundaries_%j.err
    scripts/slurm_cr15_isla_map_boundaries.sh --named --prepared "$prepared" --surfaces "$surfaces"
    --output "$root/boundaries" --closed --boundary-tokens "$tokens"
    --patches inlet outlet blade hub shroud periodic_a periodic_b)
if ((dry_run)); then
    submit boundaries "${prepare[@]}"
    boundary_job='<boundary-job-id>'
else
    boundary_job=$(submit boundaries "${prepare[@]}")
    [[ "$boundary_job" =~ ^[0-9]+$ ]]
fi
for scale in matched base64; do
    export CR15_SCALE="$scale" CR15_RUN_ROOT="$root/$scale"
    if ((dry_run)); then printf 'CR15_SCALE=%q ' "$scale"; fi
    submit "$scale" sbatch --parsable --export=ALL --exclusive --nodes=2 --ntasks=2 \
        --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=32 --mem=64G --time="$walltime" \
        --dependency="afterok:$boundary_job" --kill-on-invalid-dep=yes \
        --job-name="cr15_isla_named_$scale" --output="logs/cr15_isla_named_${scale}_%j.out" \
        --error="logs/cr15_isla_named_${scale}_%j.err" scripts/slurm_cr15_train.sh \
        --isla-backend portable --isla-boundary-root "$root/boundaries" \
        --isla-boundary-tokens "$tokens" --isla-chunk-pairs 262144 \
        --isla-train-queries 2048 --isla-eval-queries 4096 --seed 42
done
printf 'Run root %s\n' "$root"
