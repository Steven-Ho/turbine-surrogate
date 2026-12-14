#!/bin/bash
#SBATCH --job-name=cr15_geo_full_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/cr15_geo_full_test_%j.out
#SBATCH --error=logs/cr15_geo_full_test_%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load conda-py31010/3.10.10
source "${TURBINE_VENV:-$HOME/venvs/turbine-metax}/bin/activate"
source "${TURBINE_OPENGL_RUNTIME:-$PWD/turbine-opengl-jammy}/load.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TURBINE_GEO_QUERY_BACKEND=kdtree TURBINE_GEO_REFERENCE_MAX_POINTS=0
export TURBINE_GEO_CACHE_DIR="${TURBINE_GEO_CACHE_DIR:-$PWD/runs/cr15_neighbor_cache}"
export TURBINE_GEO_MEMORY_CACHE_MB=512 TURBINE_GEO_MEMORY_CACHE=32

srun --ntasks=1 --kill-on-bad-exit=1 python scripts/evaluate_cr15_velocity_checkpoint.py "$@"
