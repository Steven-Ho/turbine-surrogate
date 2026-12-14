#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=0
reuse=0
theta=0
while (($#)); do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --reuse-boundaries) reuse=1; shift ;;
        --tree) theta=1; shift ;;
        *) break ;;
    esac
done
if (($# != 1)); then
    echo 'Usage: bash scripts/submit_cr15_isla_named_pair.sh [--dry-run] [--tree] [--reuse-boundaries] BOUNDARY_PATH' >&2
    exit 2
fi
boundary_path=$(realpath -m -- "$1")
prepared=$(realpath -m -- "${CR15_PREPARED:-runs/cr15_prepared_v1}")
walltime="${CR15_ISLA_NAMED_TIME:-24:00:00}"
root="$PWD/runs/cr15_isla_named_$(date +%Y%m%d_%H%M%S)_$$"
if ((theta)); then
    root="$PWD/runs/cr15_isla_named_tree_$(date +%Y%m%d_%H%M%S)_$$"
fi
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
    test -d "$boundary_path"
    mkdir -p logs runs
    mkdir "$root"
fi
dependency=()
if ((reuse)); then
    boundary_root="$boundary_path"
    if ((!dry_run)); then
        python3 - "$boundary_root" <<'PY_CHECK'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
summary = json.loads((root / 'summary.json').read_text())
patches = json.loads((root / 'patches.json').read_text())
expected = {'inlet', 'outlet', 'blade', 'hub', 'shroud', 'periodic_a', 'periodic_b'}
if not summary.get('closed') or set(patches) != expected:
    raise SystemExit('Expected a completed full-resolution named NPZ cache')
PY_CHECK
    fi
else
    boundary_root="$root/boundaries"
    prepare=(sbatch --parsable --job-name=cr15_isla_named_boundaries
        --output=logs/cr15_isla_named_boundaries_%j.out --error=logs/cr15_isla_named_boundaries_%j.err
        scripts/slurm_cr15_isla_map_boundaries.sh --named --prepared "$prepared" --surfaces "$boundary_path"
        --output "$root/boundaries" --closed --boundary-tokens "$tokens"
        --patches inlet outlet blade hub shroud periodic_a periodic_b)
    if ((dry_run)); then
        submit boundaries "${prepare[@]}"
        boundary_job='<boundary-job-id>'
    else
        boundary_job=$(submit boundaries "${prepare[@]}")
        [[ "$boundary_job" =~ ^[0-9]+$ ]]
    fi
    dependency=(--dependency="afterok:$boundary_job" --kill-on-invalid-dep=yes)
fi
for scale in matched base64; do
    export CR15_SCALE="$scale" CR15_RUN_ROOT="$root/$scale"
    if ((dry_run)); then printf 'CR15_SCALE=%q ' "$scale"; fi
    submit "$scale" sbatch --parsable --export=ALL --exclusive --nodes=2 --ntasks=2 \
        --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=32 --mem=64G --time="$walltime" \
        "${dependency[@]}" \
        --job-name="cr15_isla_named_$scale" --output="logs/cr15_isla_named_${scale}_%j.out" \
        --error="logs/cr15_isla_named_${scale}_%j.err" scripts/slurm_cr15_train.sh \
        --isla-backend portable --isla-boundary-root "$boundary_root" \
        --isla-boundary-tokens "$tokens" --isla-chunk-pairs 262144 \
        --isla-train-queries 2048 --isla-eval-queries 4096 --seed 42 --isla-tree-theta "$theta"
done
printf 'Run root %s\n' "$root"
