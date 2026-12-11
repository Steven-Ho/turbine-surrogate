#!/bin/bash
#SBATCH --job-name=cr15_isla_reference
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/cr15_isla_reference_%j.out
#SBATCH --error=logs/cr15_isla_reference_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
output="${ISLA_REFERENCE_OUTPUT:-$PWD/runs/cr15_isla_reference_$SLURM_JOB_ID}"
run_dir="$(dirname "$output")"
mkdir -p "$run_dir"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=""
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$run_dir/warp-cache}"

runtime="${ISLA_CPU_PYTHON:-}"
if [[ -z "$runtime" ]]; then
    bootstrap="${ISLA_CPU_BOOTSTRAP:-python3.11}"
    environment="$run_dir/cpu-venv"
    if command -v "$bootstrap" >/dev/null 2>&1; then
        "$bootstrap" -m venv "$environment"
    elif [[ -n "${ISLA_CPU_BOOTSTRAP:-}" ]]; then
        printf 'Cannot find ISLA_CPU_BOOTSTRAP=%s\n' "$bootstrap" >&2
        exit 2
    else
        echo 'python3.11 unavailable; provisioning Python 3.11 with uv inside the CPU job.'
        export UV_PYTHON_INSTALL_DIR="$run_dir/uv-python" UV_CACHE_DIR="$run_dir/uv-cache"
        if command -v uv >/dev/null 2>&1; then
            uv venv --python 3.11 --seed "$environment"
        else
            if ! python3 -m pip --version >/dev/null 2>&1; then
                module load conda-py31010/3.10.10
            fi
            uv_dir="$run_dir/uv-bootstrap"
            python3 -m pip install --target "$uv_dir" uv
            PYTHONPATH="$uv_dir${PYTHONPATH:+:$PYTHONPATH}" python3 -m uv venv --python 3.11 --seed "$environment"
        fi
    fi
    runtime="$environment/bin/python"
    "$runtime" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        'torch==2.13.0+cpu' 'torchvision==0.28.0+cpu' \
        'nvidia-physicsnemo==2.3.0' 'warp-lang==1.17.0'
fi

srun --ntasks=1 --kill-on-bad-exit=1 "$runtime" scripts/probe_isla_runtime.py \
    --backend official --device cpu --theta 0 --output "$output"
test -s "$output/probe.pt"
