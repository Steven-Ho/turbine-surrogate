#!/bin/bash
# CPU-only postprocessing of complete CR15 predictions, no training allocation.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
unset SBATCH_GRES SBATCH_GPUS SBATCH_GPUS_PER_NODE SBATCH_GPUS_PER_TASK SBATCH_GPUS_PER_SOCKET
exec sbatch scripts/slurm_cr15_evaluate.sh "$@"
