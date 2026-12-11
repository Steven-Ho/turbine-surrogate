#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; shift; fi
if (($# < 1)); then
  echo 'Usage: bash scripts/submit_cr15_isla_capacity.sh [--dry-run] /path/to/CR15_case.cgns [probe options]' >&2
  exit 2
fi
mesh="$1"; shift
root="$PWD/runs/cr15_isla_capacity_$(date +%Y%m%d_%H%M%S)_$$"
script=scripts/slurm_cr15_isla_capacity.sh
prep=(sbatch --parsable --job-name=cr15_isla_capacity_prepare
      --output=logs/cr15_isla_capacity_prepare_%j.out --error=logs/cr15_isla_capacity_prepare_%j.err
      "$script" prepare --cgns "$mesh" --output "$root/mesh")
if ((dry_run)); then
  prepare_job='<prepare-job-id>'
else
  test -r "$mesh"
  mkdir -p logs "$root"
  result=$("${prep[@]}")
  prepare_job="${result%%;*}"
  [[ "$prepare_job" =~ ^[0-9]+$ ]]
  printf 'prepare\t%s\n' "$result" | tee "$root/jobs.tsv"
fi
probe=(sbatch --parsable --gres=gpu:1 --dependency="afterok:$prepare_job" --kill-on-invalid-dep=yes
       --job-name=cr15_isla_capacity_probe
       --output=logs/cr15_isla_capacity_probe_%j.out --error=logs/cr15_isla_capacity_probe_%j.err
       "$script" probe --geometry "$root/mesh/geometry.npz" --output "$root/probe" "$@")
if ((dry_run)); then
  printf '%q ' "${prep[@]}"; printf '\n'
  printf '%q ' "${probe[@]}"; printf '\n'
else
  result=$("${probe[@]}")
  printf 'probe\t%s\n' "$result" | tee -a "$root/jobs.tsv"
fi
printf 'Run root %s\n' "$root"
