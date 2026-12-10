#!/bin/bash
# Submit the official CPU reference first, then its dependent portable GPU probe.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
if (($#)); then echo 'Usage: bash scripts/submit_cr15_isla_parity.sh [--dry-run]' >&2; exit 2; fi

root="$PWD/runs/cr15_isla_parity_$(date +%Y%m%d_%H%M%S)_$$"
export ISLA_REFERENCE_OUTPUT="$root/reference-exact" ISLA_PROBE_OUTPUT="$root/portable"
reference=(sbatch --parsable --export=ALL scripts/slurm_cr15_isla_reference.sh)
if ((dry_run)); then
    reference_id='<reference-job-id>'
else
    mkdir -p logs "$(dirname "$root")"
    mkdir "$root"
    result=$("${reference[@]}")
    reference_id=${result%%;*}
    [[ "$reference_id" =~ ^[0-9]+$ ]]
    printf 'reference\t%s\n' "$result" | tee "$root/jobs.tsv"
fi

portable=(sbatch --parsable --export=ALL --dependency="afterok:$reference_id"
    --kill-on-invalid-dep=yes scripts/slurm_cr15_isla_probe.sh --backend portable
    --reference "$ISLA_REFERENCE_OUTPUT/probe.pt")
if ((dry_run)); then
    printf '%q ' "${reference[@]}"; printf '\n'
    printf '%q ' "${portable[@]}"; printf '\n'
else
    result=$("${portable[@]}")
    printf 'portable\t%s\n' "$result" | tee -a "$root/jobs.tsv"
fi
printf 'Run root %s\n' "$root"
