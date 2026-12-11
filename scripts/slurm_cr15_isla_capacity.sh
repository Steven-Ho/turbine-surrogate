#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load conda-py31010/3.10.10
source "${TURBINE_VENV:-$HOME/venvs/turbine-metax}/bin/activate"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
case "$1" in
  prepare)
    source "${TURBINE_OPENGL_RUNTIME:-$PWD/turbine-opengl-jammy}/load.sh"
    shift
    srun --ntasks=1 --kill-on-bad-exit=1 python scripts/prepare_cr15_isla_capacity.py "$@"
    ;;
  probe)
    shift
    srun --ntasks=1 --kill-on-bad-exit=1 python scripts/probe_cr15_isla_capacity.py "$@"
    ;;
  *) echo 'Choose prepare or probe' >&2; exit 2 ;;
esac
