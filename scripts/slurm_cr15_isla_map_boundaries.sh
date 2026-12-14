#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load conda-py31010/3.10.10
source "${TURBINE_VENV:-$HOME/venvs/turbine-metax}/bin/activate"
source "${TURBINE_OPENGL_RUNTIME:-$PWD/turbine-opengl-jammy}/load.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
boundary_script=scripts/prepare_cr15_isla_map_boundaries.py
if [[ "${1:-}" == --named ]]; then
    shift
    boundary_script=scripts/prepare_cr15_isla_boundaries.py
fi
if [[ "${1:-}" == --export-map-named ]]; then
    shift
    boundary_script=scripts/export_cr15_map_named_boundaries.py
fi
srun --ntasks=1 --kill-on-bad-exit=1 python "$boundary_script" "$@"
