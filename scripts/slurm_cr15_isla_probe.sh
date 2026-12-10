#!/bin/bash
#SBATCH --job-name=cr15_isla_probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/cr15_isla_probe_%j.out
#SBATCH --error=logs/cr15_isla_probe_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -z "${ISLA_PYTHON:-}" ]]; then
    module purge
    module load conda-py31010/3.10.10
    runtime="${TURBINE_VENV:-$HOME/venvs/turbine-metax}"
    source "$runtime/bin/activate"
    ISLA_PYTHON="$runtime/bin/python"
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
srun --ntasks=1 --kill-on-bad-exit=1 "$ISLA_PYTHON" \
    scripts/probe_isla_runtime.py --device cuda --output "${ISLA_PROBE_OUTPUT:-runs/cr15_isla_probe_$SLURM_JOB_ID}" "$@"
