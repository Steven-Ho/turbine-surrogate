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
run_ori_task() {
  local task="$1" root="$2" seed arm output
  shift 2
  if [[ ! "$task" =~ ^[0-8]$ ]]; then
    echo 'ORI task must be in 0–8' >&2
    return 2
  fi
  seed=$((42 + task / 3))
  arm=$((task % 3))
  local arms=(transfer random random)
  local rates=(0.0001 0.0001 0.0003)
  local labels=(a b_lr1 b_lr3)
  local step=("${launch[@]}")
  local resume=()
  output="$root/${labels[$arm]}_s$seed"
  if [[ "$stage" == ori-node ]]; then
    step=(srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1 --kill-on-bad-exit=1
      --output="logs/data_th_${SLURM_JOB_ID}_${labels[$arm]}_s$seed.out"
      --error="logs/data_th_${SLURM_JOB_ID}_${labels[$arm]}_s$seed.err" python)
    if [[ " $* " == *" --diagnose-velocity "* ]]; then
      :
    elif [[ -f "$output/report.json" ]]; then
      printf 'Skipping completed run %s\n' "$output"
      return 0
    elif [[ -f "$output/last.pt" ]]; then
      resume=(--resume)
    fi
  fi
  "${step[@]}" scripts/train_data_th.py "${common[@]}" --nodes 0 --epochs 100 --freeze 10 \
    --init "${arms[$arm]}" --lr "${rates[$arm]}" --seed "$seed" --output "$output" "${resume[@]}" "$@"
}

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
    run_ori_task "${SLURM_ARRAY_TASK_ID:?Submit as an array with tasks 0–8}" \
      "${DATA_TH_RUN_ROOT:-$PWD/runs/data_th_ori_array_${SLURM_ARRAY_JOB_ID}}" "$@"
    ;;
  ori-node)
    seed="${DATA_TH_ORI_SEED:-42}"
    if [[ ! "$seed" =~ ^4[234]$ ]]; then
      echo 'DATA_TH_ORI_SEED must be 42, 43 or 44' >&2
      exit 2
    fi
    root="${DATA_TH_RUN_ROOT:-$PWD/runs/data_th_ori_node_${SLURM_JOB_ID}}"
    pids=()
    for arm in 0 1 2; do
      run_ori_task "$(((seed - 42) * 3 + arm))" "$root" "$@" &
      pids+=("$!")
    done
    result=0
    for pid in "${pids[@]}"; do
      wait "$pid" || result=1
    done
    exit "$result"
    ;;
  ori-interior)
    root="${DATA_TH_RUN_ROOT:?Set DATA_TH_RUN_ROOT to the existing ORI A/B directory}"
    diagnostic="$root/interior_${SLURM_JOB_ID}"
    mkdir "$diagnostic"
    wall="${DATA_TH_INTERIOR_WALL_CACHE:-$diagnostic/wall_vertices.npz}"
    if [[ -z "${DATA_TH_INTERIOR_WALL_CACHE:-}" ]]; then
      "${launch[@]}" scripts/diagnose_data_th_interior.py prepare --prepared "$prepared" \
        --raw "$DATA_TH_ROOT" --output "$wall"
    fi
    "${parallel[@]}" scripts/diagnose_data_th_interior.py evaluate "${common[@]}" \
      --checkpoint "${DATA_TH_INTERIOR_CHECKPOINT:-$root/a_s42/best.pt}" --wall-cache "$wall" \
      --output "$diagnostic/case006_metrics.json"
    ;;
  ori-neighbors)
    policy="${DATA_TH_NEIGHBOR_POLICY:?Choose nearest or stratified}"
    case "$policy" in
      nearest|stratified) ;;
      *) echo 'Invalid DATA_TH_NEIGHBOR_POLICY' >&2; exit 2 ;;
    esac
    export TURBINE_GEO_TREE_WORKERS="${TURBINE_GEO_TREE_WORKERS:-8}"
    run="$experiment/a_neighbors_$policy"
    wall="${DATA_TH_INTERIOR_WALL_CACHE:-$experiment/wall_vertices.npz}"
    if [[ ! -f "$wall" ]]; then
      "${launch[@]}" scripts/diagnose_data_th_interior.py prepare --prepared "$prepared" \
        --raw "$DATA_TH_ROOT" --output "$wall"
    fi
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --nodes 0 --epochs 400 --freeze 10 \
      --init transfer --lr 1e-3 --roles --no-early-stop --equal-unfreeze-lr --seed 42 \
      --neighbor-policy "$policy" --output "$run" "$@"
    "${parallel[@]}" scripts/diagnose_data_th_interior.py evaluate "${common[@]}" \
      --checkpoint "$run/best.pt" --wall-cache "$wall" --output "$run/case006_metrics.json"
    ;;
  ori-response)
    method="${DATA_TH_RESPONSE_METHOD:?Choose delta, residual, film or outlet}"
    case "$method" in
      delta|residual|film|outlet) ;;
      *) echo 'Invalid DATA_TH_RESPONSE_METHOD' >&2; exit 2 ;;
    esac
    flags=(--response-method "$method")
    if [[ "$method" == outlet ]]; then
      outlet="$experiment/outlet_vertices.npz"
      if [[ ! -f "$outlet" ]]; then
        "${launch[@]}" scripts/prepare_data_th_outlet.py --prepared "$prepared" \
          --raw "$DATA_TH_ROOT" --output "$outlet"
      fi
      flags+=(--outlet-cache "$outlet")
    fi
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --nodes 0 --epochs 400 --freeze 10 \
      --init transfer --lr 1e-3 --roles --no-early-stop --equal-unfreeze-lr --seed 42 \
      "${flags[@]}" --output "$experiment/a_response_$method" "$@"
    ;;
  ori-velocity-weight)
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --nodes 0 --epochs 400 --freeze 10 \
      --init transfer --lr 1e-3 --roles --no-early-stop --equal-unfreeze-lr --seed 42 \
      --velocity-weight 2 --output "$experiment/a_velocity_weight_s42"
    ;;
  ori-s1|ori-thermal-response)
    diagnostic=s1_velocity
    diagnostic_flags=()
    if [[ "$stage" == ori-thermal-response ]]; then
      diagnostic=thermal_response
      diagnostic_flags=(--thermal-response-only)
    fi
    root="${DATA_TH_RUN_ROOT:?Set DATA_TH_RUN_ROOT to the existing A/B experiment directory}"
    pids=()
    for arm in a b; do
      run="$root/${arm}_s42"
      srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gres=gpu:1 \
        --kill-on-bad-exit=1 --output="logs/data_th_${SLURM_JOB_ID}_s1_$arm.out" \
        --error="logs/data_th_${SLURM_JOB_ID}_s1_$arm.err" python scripts/diagnose_data_th_s1.py \
        "${common[@]}" --raw "$DATA_TH_ROOT" --checkpoint "$run/best.pt" --output "$run/$diagnostic" "${diagnostic_flags[@]}" &
      pids+=("$!")
    done
    result=0
    for pid in "${pids[@]}"; do
      wait "$pid" || result=1
    done
    exit "$result"
    ;;
  ori-scale)
    mkdir -p "$experiment"
    result=0
    for cards in 1 2 4; do
      step=(srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=128G \
        --gres="gpu:$cards" --kill-on-bad-exit=1 python)
      if ((cards > 1)); then
        step+=(-m torch.distributed.run --standalone --nproc_per_node="$cards")
        for amp in off bf16; do
          parity_log="$experiment/parity_${cards}gpu_$amp"
          parity_status=0
          "${step[@]}" scripts/train_data_th.py "${common[@]}" --mode parity --amp "$amp" \
            --roles --nodes 2049 --output "$parity_log" >"$parity_log.out" 2>"$parity_log.err" || parity_status=$?
          printf 'Parity GPUs=%s amp=%s exit=%s\n' "$cards" "$amp" "$parity_status"
        done
      fi
      name="$experiment/fit_${cards}gpu"
      fit_status=0
      "${step[@]}" scripts/train_data_th.py "${common[@]}" --nodes 0 --epochs 2 \
        --init random --lr 0.001 --roles --no-early-stop --output "$name" \
        >"$name.out" 2>"$name.err" || fit_status=$?
      printf 'Timing GPUs=%s exit=%s\n' "$cards" "$fit_status"
      if ((fit_status)); then result=1; fi
    done
    exit "$result"
    ;;
  ori-baseline)
    case "${DATA_TH_BASELINE_ARM:-both}" in
      both) labels=(a b) ;;
      a) labels=(a) ;;
      b) labels=(b) ;;
      *) echo 'DATA_TH_BASELINE_ARM must be both, a or b' >&2; exit 2 ;;
    esac
    root="${DATA_TH_RUN_ROOT:-$PWD/runs/data_th_ori_baseline_${SLURM_JOB_ID}}"
    pids=()
    for label in "${labels[@]}"; do
      init=transfer
      lr_flags=(--equal-unfreeze-lr)
      if [[ "$label" == b ]]; then init=random; lr_flags=(); fi
      for seed in 42 43 44; do
        name="${label}_s$seed"
        output="$root/$name"
        resume=()
        if [[ -f "$output/report.json" ]]; then
          printf 'Skipping completed run %s\n' "$output"
          continue
        elif [[ -f "$output/last.pt" ]]; then
          resume=(--resume)
        fi
        srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 --kill-on-bad-exit=1 \
          --output="logs/data_th_${SLURM_JOB_ID}_$name.out" --error="logs/data_th_${SLURM_JOB_ID}_$name.err" \
          python scripts/train_data_th.py "${common[@]}" --nodes 0 --epochs 400 --freeze 10 \
          --init "$init" --lr 0.001 --roles --no-early-stop "${lr_flags[@]}" --seed "$seed" \
          --output "$output" "${resume[@]}" "$@" &
        pids+=("$!")
      done
    done
    result=0
    for pid in "${pids[@]}"; do
      wait "$pid" || result=1
    done
    exit "$result"
    ;;
  fit)
    "${parallel[@]}" scripts/train_data_th.py "${common[@]}" --output "$fit_output" "$@"
    ;;
  *) echo 'DATA_TH_STAGE must be gate, single, full, ori-array, ori-node, ori-interior, ori-neighbors, ori-response, ori-velocity-weight, ori-s1, ori-thermal-response, ori-scale, ori-baseline or fit' >&2; exit 2 ;;
esac
