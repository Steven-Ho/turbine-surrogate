#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
if (($# != 1)); then
    echo 'Usage: bash scripts/submit_cr15_isla_optimizations.sh [--dry-run] COMPLETED_BOUNDARY_CACHE' >&2
    exit 2
fi
boundary_root=$(realpath -m -- "$1")
prepared=$(realpath -m -- "${CR15_PREPARED:-runs/cr15_prepared_v1}")
epochs="${CR15_ISLA_OPT_EPOCHS:-8}"
root="$PWD/runs/cr15_isla_opt_$(date +%Y%m%d_%H%M%S)_$$"
[[ "$epochs" =~ ^[1-9][0-9]*$ ]]
for name in $(compgen -v CR15_); do unset "$name"; done
export CR15_PREPARED="$prepared" CR15_MODEL=ISLA CR15_SCALE=matched
export CR15_GPUS_PER_NODE=8 CR15_BATCH_CASES=16 CR15_EPOCHS="$epochs"
export CR15_PATIENCE="$((epochs+1))" CR15_EPOCH_BUDGET=0 CR15_TRACK_VELOCITY=1
export CR15_LEARNING_RATE=0.001 CR15_BETA2=0.95
if ((!dry_run)); then
    test -r "$prepared/summary.json"
    python3 - "$boundary_root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
summary = json.loads((root / 'summary.json').read_text())
patches = json.loads((root / 'patches.json').read_text())
expected = {'inlet', 'outlet', 'blade', 'hub', 'shroud', 'periodic_a', 'periodic_b'}
if not summary.get('closed') or set(patches) != expected:
    raise SystemExit('Expected the completed full-resolution named NPZ cache')
PY
    mkdir -p logs "$root"
fi

submit() {
    local name="$1" amp="$2" theta="$3"
    export CR15_RUN_ROOT="$root/$name" CR15_AMP="$amp"
    local -a command=(sbatch --parsable --export=ALL --exclusive --nodes=2 --ntasks=2
        --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=32 --mem=64G --time=08:00:00
        --job-name="cr15_isla_opt_$name" --output="logs/cr15_isla_opt_${name}_%j.out"
        --error="logs/cr15_isla_opt_${name}_%j.err" scripts/slurm_cr15_train.sh
        --isla-backend portable --isla-boundary-root "$boundary_root"
        --isla-boundary-tokens 200000 --isla-chunk-pairs 262144
        --isla-train-queries 2048 --isla-eval-queries 4096 --seed 42 --isla-tree-theta "$theta")
    if ((dry_run)); then
        printf 'CR15_AMP=%q CR15_RUN_ROOT=%q ' "$amp" "$CR15_RUN_ROOT"
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        local job
        job=$("${command[@]}")
        printf '%s\t%s\n' "$name" "$job" | tee -a "$root/jobs.tsv"
    fi
}
submit exact_fp32 off 0
submit exact_bf16 bf16 0
submit tree_fp32 off 1
printf 'Run root %s\n' "$root"
