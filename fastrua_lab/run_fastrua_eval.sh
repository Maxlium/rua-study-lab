#!/usr/bin/env bash
# Isolated runner for Fast-RUA local LIBERO evaluation on 2x RTX 4090.
# GPU 0: vLLM (Fast-RUA-4B-SFT, SPEC_METHOD=none, non-thinking mode)
# GPU 1: SAM3 (:18300) + LIBERO EGL simulator
#
# Examples:
#   bash run_fastrua_eval.sh                           # runs libero_goal_t0 seed 0
#   TASK=libero_spatial_t0 SEED=0 bash run_fastrua_eval.sh
#   KEEP_SAM3=1 TASK=libero_object_t0 bash run_fastrua_eval.sh
#   bash run_fastrua_eval.sh stop                      # stop any lingering SAM3 server
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./env_fastrua.sh
source "${SCRIPT_DIR}/env_fastrua.sh"

if [[ "${1:-}" == "stop" ]]; then
  bash "${FASTRUA_REPO_DIR}/harness/scripts/sam3_service.sh" stop "${SAM3_PORT:-18300}" || true
  exit 0
fi

export MODEL_PATH="${MODEL_PATH:-${FASTRUA_STATE_DIR}/models/Fast-RUA-4B-SFT}"
export SERVED_NAME="${SERVED_NAME:-fast-rua-4b-sft}"
export SPEC_METHOD="${SPEC_METHOD:-none}"
export ENABLE_THINKING="${ENABLE_THINKING:-false}"
export VLLM_GPUS="${VLLM_GPUS:-1}"
export SIM_GPUS="${SIM_GPUS:-0}"
export SAM3_GPU="${SAM3_GPU:-0}"
export EGL="${EGL:-0}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
export TEMPERATURE="${TEMPERATURE:-0.0}"
export TOP_P="${TOP_P:-1.0}"
export TASK="${TASK:-libero_goal_t0}"
export SEED="${SEED:-0}"
export OUT_DIR="${OUT_DIR:-${FASTRUA_STATE_DIR}/outputs/eval_libero_$(date +%Y%m%d_%H%M%S)}"
export KEEP_SAM3="${KEEP_SAM3:-0}"

cleanup_sam3() {
  if [[ "${KEEP_SAM3}" != "1" ]]; then
    echo "[run_fastrua_eval] Stopping SAM3 server on port ${SAM3_PORT:-18300} to free GPU VRAM..."
    bash "${FASTRUA_REPO_DIR}/harness/scripts/sam3_service.sh" stop "${SAM3_PORT:-18300}" >/dev/null 2>&1 || true
  fi
}
trap cleanup_sam3 EXIT INT TERM

echo "[run_fastrua_eval] Task=${TASK} Seed=${SEED} Model=${MODEL_PATH} Out=${OUT_DIR}"
bash "${FASTRUA_REPO_DIR}/examples/eval/eval_libero.sh" "$@"
