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

# Data_TH defaults for this cluster. Submission-time environment values override them.
DATA_TH_ROOT="${DATA_TH_ROOT:-$HOME/Dataset/Data_TH}"
DATA_TH_SOURCE="${DATA_TH_SOURCE:-$PWD/runs/cr15_geo_beta095_1600_20261204_131023_1304095/velocity/GeoTransolver/best_velocity.pt}"
experiment="${DATA_TH_RUN_ROOT:-$PWD/runs/data_th_${SLURM_JOB_ID}}"
fit_output="${DATA_TH_FIT_OUTPUT:-$experiment/fit}"
gpu_count="${DATA_TH_GPUS:-4}"
stage="${DATA_TH_STAGE:-gate}"
if [[ ! -r "$DATA_TH_SOURCE" || ! -f "$DATA_TH_SOURCE" ]]; then
  printf 'Cannot read CR15 checkpoint: %s\n' "$DATA_TH_SOURCE" >&2
  exit 2
fi

module purge
module load conda-py31010/3.10.10
source "${TURBINE_VENV:-$HOME/venvs/turbine-metax}/bin/activate"
source "${TURBINE_OPENGL_RUNTIME:-$PWD/turbine-opengl-jammy}/load.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TURBINE_GEO_QUERY_BACKEND=kdtree TURBINE_GEO_REFERENCE_MAX_POINTS=0
export TURBINE_GEO_CACHE_DIR="${TURBINE_GEO_CACHE_DIR:-$PWD/runs/data_th_neighbors}"
export TURBINE_GEO_MEMORY_CACHE=4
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
  "${launch[@]}" scripts/prepare_data_th.py --root "$DATA_TH_ROOT" --output "$prepared" --schemes "${prepare_schemes[@]}"
fi
mkdir -p "$experiment"
case "$stage" in
  gate|single)
    if [[ "$stage" == gate ]]; then
      for amp in off bf16; do
        "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --mode parity --amp "$amp" --nodes 2049 \
          --output "$experiment/parity_$amp" "$@"
      done
    fi
    "${launch[@]}" scripts/train_data_th.py "${common[@]}" --mode capacity --nodes 100000 --updates 2 \
      --output "$experiment/ori_100k" "$@"
    ;;
  full)
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --mode capacity --nodes 0 --updates 2 \
      --output "$experiment/ori_full" "$@"
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --mode capacity --nodes 0 --updates 1 --resume \
      --output "$experiment/ori_full" "$@"
    ;;
  ori-array)
    task="${SLURM_ARRAY_TASK_ID:?Submit as an array with tasks 0–8}"
    if [[ ! "$task" =~ ^[0-8]$ ]]; then
      echo 'ORI array task must be in 0–8' >&2
      exit 2
    fi
    seed=$((42 + task / 3))
    arms=(transfer random random)
    rates=(0.0001 0.0001 0.0003)
    labels=(a b_lr1 b_lr3)
    arm=$((task % 3))
    root="${DATA_TH_RUN_ROOT:-$PWD/runs/data_th_ori_array_${SLURM_ARRAY_JOB_ID}}"
    output="$root/${labels[$arm]}_s$seed"
    "${launch[@]}" scripts/train_data_th.py "${common[@]}" --nodes 0 --epochs 100 --freeze 10 \
      --init "${arms[$arm]}" --lr "${rates[$arm]}" --seed "$seed" --output "$output" "$@"
    ;;
  fit)
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --output "$fit_output" "$@"
    ;;
  *) echo 'DATA_TH_STAGE must be gate, single, full, ori-array or fit' >&2; exit 2 ;;
esac
