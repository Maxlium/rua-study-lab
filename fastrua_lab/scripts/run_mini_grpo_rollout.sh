#!/usr/bin/env bash
# Stage 4 Mini GRPO Phase A: Sample a group of N=4 online rollouts on the SAME initial state
# using Fast-RUA-4B-SFT at RL sampling settings (temperature=1.0, top_p=1.0, enable_thinking=false).
# Reuses a single vLLM (GPU 1) + SAM3 (GPU 0) + local_gateway instance, then shuts all services down.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../env_fastrua.sh
source "${REPO_ROOT}/fastrua_lab/env_fastrua.sh"
# shellcheck source=/dev/null
source "${FASTRUA_STATE_DIR}/config/harness_env.sh"

TASK="${TASK:-libero_10_t0}"
SEED="${SEED:-0}"
GROUP_N="${GROUP_N:-4}"
MAX_TURNS="${MAX_TURNS:-25}"
BUDGET_S="${BUDGET_S:-180}"
OUT_DIR="${OUT_DIR:-${FASTRUA_STATE_DIR}/outputs/mini_grpo_rollouts}"
MODEL_PATH="${MODEL_PATH:-${FASTRUA_STATE_DIR}/models/Fast-RUA-4B-SFT}"
SERVED_NAME="fast-rua-4b-sft"
VLLM_PORT=18080
GW_PORT=48710
SAM3_PORT=18300

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/server_logs"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  bash "${FASTRUA_REPO_DIR}/harness/scripts/sam3_service.sh" stop "${SAM3_PORT}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

echo "[mini_grpo] Starting SAM3 on GPU 0 port ${SAM3_PORT}..."
SAM3_CHECKPOINT_PATH="${FASTRUA_STATE_DIR}/models/sam3.pt" \
  bash "${FASTRUA_REPO_DIR}/harness/scripts/sam3_service.sh" start 0 "${SAM3_PORT}"

echo "[mini_grpo] Starting vLLM (Fast-RUA-4B-SFT, T=1.0, top_p=1.0) on GPU 1 port ${VLLM_PORT}..."
CUDA_VISIBLE_DEVICES=1 \
MODEL_PATH="${MODEL_PATH}" \
SERVED_NAME="${SERVED_NAME}" \
PORT="${VLLM_PORT}" \
SPEC_METHOD=none \
ENABLE_THINKING=false \
GPU_MEM_UTIL=0.85 \
MAX_MODEL_LEN=32768 \
MAX_NUM_SEQS=4 \
MAX_NUM_BATCHED_TOKENS=4096 \
MAX_NEW_TOKENS=2048 \
TEMPERATURE=1.0 \
TOP_P=1.0 \
PYTHON_BIN="${PYTHON_BIN}" \
  bash "${FASTRUA_REPO_DIR}/serving/serve_vllm.sh" > "${OUT_DIR}/server_logs/vllm.log" 2>&1 &
PIDS+=($!)
VLLM_PID=${PIDS[-1]}

"${PYTHON_BIN}" - "${VLLM_PORT}" "${VLLM_PID}" <<'PY'
import os, sys, time, urllib.request
port, pid = int(sys.argv[1]), int(sys.argv[2])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
t0 = time.time()
while time.time() - t0 < 300:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit("vLLM exited early; check vllm.log")
    try:
        with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
            if r.status == 200:
                print(f"[mini_grpo] vLLM ready in {time.time() - t0:.1f}s", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
sys.exit("Timed out waiting for vLLM")
PY

echo "[mini_grpo] Starting local_gateway on port ${GW_PORT} (T=1.0, top_p=1.0)..."
"${PYTHON_BIN}" -u "${FASTRUA_REPO_DIR}/serving/local_gateway.py" \
  --port "${GW_PORT}" \
  --model "${SERVED_NAME}" \
  --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
  --records-dir "${OUT_DIR}/server_logs/gateway_records" \
  --temperature 1.0 \
  --top-p 1.0 \
  > "${OUT_DIR}/server_logs/gateway.log" 2>&1 &
PIDS+=($!)

sleep 2

export OPENAI_API_KEY=local-eval
export PYTHONPATH="${FASTRUA_REPO_DIR}/harness/src"

for (( i=1; i<=GROUP_N; i++ )); do
  echo ""
  echo "[mini_grpo] === Rollout ${i}/${GROUP_N} | task=${TASK} seed=${SEED} (same initial state!) ==="
  "${RUA_HARNESS_PYTHON}" -u -m rua_harness.benches.run \
    --bench libero \
    --task "${TASK}" \
    --seed "${SEED}" \
    --profile libero \
    --python "${RUA_HARNESS_LIBERO_PYTHON}" \
    --env-file "${RUA_HARNESS_LIBERO_ENV}" \
    --egl 0 \
    --out "${OUT_DIR}/rollout_${i}" \
    --set api=openai \
    --set "api_base=http://127.0.0.1:${GW_PORT}/v1" \
    --set "model=${SERVED_NAME}" \
    --set "sam3_url=http://127.0.0.1:${SAM3_PORT}" \
    --set responses=false \
    --set stream=false \
    --set reasoning_effort= \
    --set depth=true \
    --set "max_turns=${MAX_TURNS}" \
    --set "budget_s=${BUDGET_S}" \
    --set images_max=16 \
    --set images_low=10
done

echo ""
echo "[mini_grpo] All ${GROUP_N} rollouts finished! Stopping services to free VRAM..."
