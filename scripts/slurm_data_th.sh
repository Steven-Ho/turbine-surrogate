#!/bin/bash
#SBATCH --job-name=data_th_geo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --output=logs/data_th_geo_%j.out
#SBATCH --error=logs/data_th_geo_%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load conda-py31010/3.10.10
source "${TURBINE_VENV:-$HOME/venvs/turbine-metax}/bin/activate"
source "${TURBINE_OPENGL_RUNTIME:-$PWD/turbine-opengl-jammy}/load.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TURBINE_GEO_QUERY_BACKEND=kdtree TURBINE_GEO_REFERENCE_MAX_POINTS=0
export TURBINE_GEO_CACHE_DIR="${TURBINE_GEO_CACHE_DIR:-$PWD/runs/data_th_neighbors}"
export TURBINE_GEO_MEMORY_CACHE=4
: "${DATA_TH_SOURCE:?Set DATA_TH_SOURCE to the CR15 checkpoints.zip}"
experiment="${DATA_TH_RUN_ROOT:-$PWD/runs/data_th_${SLURM_JOB_ID}}"
gpu_count="${DATA_TH_GPUS:-4}"
stage="${DATA_TH_STAGE:-gate}"
prepare_schemes=(ORI)
if [[ "$stage" == fit ]]; then
  collect_schemes=0
  for arg in "$@"; do
    case "$arg" in
      --schemes) prepare_schemes=(); collect_schemes=1 ;;
      --schemes=*) prepare_schemes=("${arg#--schemes=}"); collect_schemes=1 ;;
      -*) collect_schemes=0 ;;
      *) if ((collect_schemes)); then prepare_schemes+=("$arg"); fi ;;
    esac
  done
fi
if ((${#prepare_schemes[@]} == 0)); then
  echo '--schemes needs at least one Data_TH scheme' >&2
  exit 2
fi
scheme_suffix="$(IFS=_; printf '%s' "${prepare_schemes[*]}")"
prepared="${DATA_TH_PREPARED:-$PWD/runs/data_th_prepared_v1_$scheme_suffix}"
common=(--prepared "$prepared" --source "$DATA_TH_SOURCE")
launch=(srun --ntasks=1 --kill-on-bad-exit=1 python)
parallel=("${launch[@]}" -m torch.distributed.run --standalone --nproc_per_node="$gpu_count")
if [[ ! -f "$prepared/manifest.json" ]]; then
  : "${DATA_TH_ROOT:?Set DATA_TH_ROOT to the directory containing CGNS and 工况参数.xlsx}"
  "${launch[@]}" scripts/prepare_data_th.py --root "$DATA_TH_ROOT" --output "$prepared" --schemes "${prepare_schemes[@]}"
fi
mkdir -p "$experiment"
case "$stage" in
  gate)
    for amp in off bf16; do
      "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --mode parity --amp "$amp" --nodes 2049 \
        --output "$experiment/parity_$amp" "$@"
    done
    "${launch[@]}" scripts/train_data_th.py "${common[@]}" --mode capacity --nodes 100000 --updates 2 \
      --output "$experiment/ori_100k" "$@"
    ;;
  full)
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --mode capacity --nodes 0 --updates 2 \
      --output "$experiment/ori_full" "$@"
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --mode capacity --nodes 0 --updates 1 --resume \
      --output "$experiment/ori_full" "$@"
    ;;
  fit)
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --output "${DATA_TH_FIT_OUTPUT:?Set DATA_TH_FIT_OUTPUT}" "$@"
    ;;
  *) echo 'DATA_TH_STAGE must be gate, full or fit' >&2; exit 2 ;;
esac
