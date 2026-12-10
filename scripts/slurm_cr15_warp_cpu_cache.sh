#!/bin/bash
#SBATCH --job-name=cr15_warp_cpu_cache
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/cr15_warp_cpu_cache_%j.out
#SBATCH --error=logs/cr15_warp_cpu_cache_%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load conda-py31010/3.10.10
source "${TURBINE_VENV:-$HOME/venvs/turbine-metax}/bin/activate"
source "${TURBINE_OPENGL_RUNTIME:-$PWD/turbine-opengl-jammy}/load.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TURBINE_GEO_CACHE_DIR="${TURBINE_GEO_CACHE_DIR:-$PWD/runs/cr15_neighbor_cache}"
export TURBINE_GEO_MEMORY_CACHE=0
export TURBINE_GEO_WARP_CPU_LIBRARY="${TURBINE_GEO_WARP_CPU_LIBRARY:-$PWD/runs/cr15_warp_cpu/libwarp_cpu.so}"
mkdir -p "$(dirname "$TURBINE_GEO_WARP_CPU_LIBRARY")"
library_tmp="$(mktemp "${TURBINE_GEO_WARP_CPU_LIBRARY}.XXXXXX")"
trap 'rm -f "$library_tmp"' EXIT
"${CXX:-c++}" -std=c++11 -O3 -shared -fPIC tfai/models/_vendor/geotransolver2/warp_cpu.cpp -o "$library_tmp"
chmod 755 "$library_tmp"
mv -f "$library_tmp" "$TURBINE_GEO_WARP_CPU_LIBRARY"
srun --ntasks=1 --kill-on-bad-exit=1 python scripts/precompute_cr15_warp_cpu.py \
    --prepared "${CR15_PREPARED:-$PWD/runs/cr15_prepared_v1}" "$@"
