#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

GPU_ID="${GPU_ID:-1}"
MASTER_PORT="${MASTER_PORT:-15371}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT="${CHECKPOINT:-results/train/ckpts/ckpt.1.pth}"
CHECKPOINT_LABEL="$(basename "${CHECKPOINT}" .pth)"
CHECKPOINT_LABEL="${CHECKPOINT_LABEL//./}"
LOG_DIR="results/eval_${CHECKPOINT_LABEL}_logs"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

run_eval() {
  local gpu_id="$1"
  local master_port="$2"
  local dataset_config="$3"
  local dataset_name="$4"
  local split="$5"
  local run_name="eval_${CHECKPOINT_LABEL}_${dataset_name}_${split}"
  local exp_config="exp_config/ddppo_imagenav_gibson.yaml,policy,reward,${dataset_config},sensors,L2V-Nav,eval"

  echo "[GPU ${gpu_id}] ${dataset_name}/${split} -> results/${run_name}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" -m torch.distributed.launch \
    --nproc_per_node=1 \
    --master_port="${master_port}" \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    run.py \
    --exp-config "${exp_config}" \
    --run-type eval \
    --model-dir "results/${run_name}" \
    habitat_baselines.eval_ckpt_path_dir "${CHECKPOINT}" \
    habitat_baselines.eval.split "${split}" \
    2>&1 | tee "${LOG_DIR}/${run_name}.log"
}

FAILURES=()

run_and_record() {
  local dataset_config="$1"
  local dataset_name="$2"
  local split="$3"
  local status=0

  if run_eval "${GPU_ID}" "${MASTER_PORT}" "${dataset_config}" "${dataset_name}" "${split}"; then
    echo "[OK] ${dataset_name}/${split}"
  else
    status=$?
    FAILURES+=("${dataset_name}/${split} (exit ${status})")
    echo "[FAIL] ${dataset_name}/${split} (exit ${status}); continuing with the next split." >&2
  fi
}

echo "Running all ${CHECKPOINT_LABEL} evaluations sequentially on GPU ${GPU_ID}."
run_and_record dataset-hm3d hm3d val_easy
run_and_record dataset-hm3d hm3d val_medium
run_and_record dataset-hm3d hm3d val_hard
run_and_record dataset-mp3d mp3d test_easy
run_and_record dataset-mp3d mp3d test_medium
run_and_record dataset-mp3d mp3d test_hard
# The supplied Gibson ImageNav data has one val split, not difficulty splits.
run_and_record dataset gibson val

if (( ${#FAILURES[@]} > 0 )); then
  printf 'Failed evaluations:\n'
  printf '  - %s\n' "${FAILURES[@]}" >&2
  exit 1
fi

echo "All ${CHECKPOINT_LABEL} evaluations completed successfully."
