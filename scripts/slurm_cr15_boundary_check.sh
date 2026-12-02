#!/bin/bash
#SBATCH --job-name=cr15_boundaries
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/cr15_boundaries_%j.out
#SBATCH --error=logs/cr15_boundaries_%j.err
set -eo pipefail
module purge
module load conda-py31010/3.10.10
source "${TURBINE_VENV:-$HOME/venvs/turbine-metax}/bin/activate"
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec python scripts/diagnose_cr15_boundaries.py --prepared "${CR15_PREPARED:-$PWD/runs/cr15_prepared_v1}" "$@"
