#!/usr/bin/env bash
# Setup script for Fast-RUA local inference & LIBERO evaluation on 2x RTX 4090.
# Strictly isolated inside /data/maxlium/RUA_test/.fast_rua_state/ — NEVER touches ORA (.local_state/) or $HOME.
#
# Usage:
#   bash scripts/setup_fastrua_infer.sh                # run all steps
#   bash scripts/setup_fastrua_infer.sh server         # only vLLM server env
#   bash scripts/setup_fastrua_infer.sh harness        # only harness policy env
#   bash scripts/setup_fastrua_infer.sh sam3           # only SAM3 env + weights
#   bash scripts/setup_fastrua_infer.sh libero         # only LIBERO-PRO simulator env + assets
#   bash scripts/setup_fastrua_infer.sh model          # only Fast-RUA-4B-SFT download
#   bash scripts/setup_fastrua_infer.sh config         # only harness_env.sh generation
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../env_fastrua.sh
source "${REPO_ROOT}/fastrua_lab/env_fastrua.sh"

MODEL_REPO_MS="${MODEL_REPO_MS:-haodong123/Fast-RUA-4B-SFT}"
MODEL_REPO_HF="${MODEL_REPO_HF:-Haodong082399/Fast-RUA-4B-SFT}"
MODEL_DIR="${MODEL_DIR:-${FASTRUA_STATE_DIR}/models/Fast-RUA-4B-SFT}"
SAM3_WEIGHTS="${FASTRUA_STATE_DIR}/models/sam3.pt"
SAM3_SHA256="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
SAM3_MS_URL="https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt"

log() { printf '\n[setup_fastrua %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

UV_BIN="${FASTRUA_STATE_DIR}/bin/uv"
ensure_uv() {
  if [[ ! -x "${UV_BIN}" ]]; then
    log "Bootstrapping pinned uv via Fast-RUA server installer..."
    WORK_DIR="${FASTRUA_STATE_DIR}" bash "${FASTRUA_REPO_DIR}/scripts/install.sh" server
  fi
  export PATH="${FASTRUA_STATE_DIR}/bin:${PATH}"
}

ensure_py311() {
  ensure_uv
  local py311=""
  py311="$(ls -1 "${UV_PYTHON_INSTALL_DIR}"/cpython-3.11*/bin/python3.11 2>/dev/null | head -n 1 || true)"
  if [[ -z "${py311}" || ! -x "${py311}" ]]; then
    log "Installing managed Python 3.11 strictly into ${UV_PYTHON_INSTALL_DIR}..." >&2
    "${UV_BIN}" python install 3.11 >&2
    py311="$(ls -1 "${UV_PYTHON_INSTALL_DIR}"/cpython-3.11*/bin/python3.11 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -z "${py311}" || ! -x "${py311}" || "${py311}" != "${FASTRUA_STATE_DIR}/"* ]]; then
    echo "ERROR: Python 3.11 resolved outside ${FASTRUA_STATE_DIR}: ${py311}" >&2
    exit 1
  fi
  echo "${py311}"
}

step_server() {
  log "=== Step 1/6: Installing Fast-RUA vLLM server env (${FASTRUA_STATE_DIR}/envs/server) ==="
  WORK_DIR="${FASTRUA_STATE_DIR}" bash "${FASTRUA_REPO_DIR}/scripts/install.sh" server
  local py="${FASTRUA_STATE_DIR}/envs/server/bin/python"
  # Ensure qwen-vl-utils & httpx exist for Qwen3.5 VL serving and local_gateway.py
  if ! "${py}" -c "import httpx, qwen_vl_utils" >/dev/null 2>&1; then
    "${UV_BIN}" pip install --python "${py}" \
      --constraint "${FASTRUA_REPO_DIR}/scripts/install/verl/constraints.txt" \
      httpx qwen-vl-utils
  fi
  "${py}" -c "import torch, vllm, transformers, httpx; print('server OK:', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__)"
}

step_harness() {
  log "=== Step 2/6: Installing Fast-RUA harness env (${FASTRUA_STATE_DIR}/envs/harness) ==="
  local py311 venv py
  py311="$(ensure_py311)"
  venv="${FASTRUA_STATE_DIR}/envs/harness"
  py="${venv}/bin/python"
  if [[ ! -x "${py}" ]]; then
    "${UV_BIN}" venv --python "${py311}" "${venv}"
  fi
  "${UV_BIN}" pip install --python "${py}" -r "${FASTRUA_REPO_DIR}/harness/requirements.txt" modelscope huggingface_hub
  "${py}" -c "import numpy, cv2, PIL, httpx, yaml, modelscope; print('harness OK')"
}

step_sam3() {
  log "=== Step 3/6: Installing isolated Fast-RUA SAM3 env (${FASTRUA_STATE_DIR}/envs/sam3) ==="
  local py311 venv py
  py311="$(ensure_py311)"
  venv="${FASTRUA_STATE_DIR}/envs/sam3"
  py="${venv}/bin/python"
  if [[ ! -x "${py}" ]]; then
    "${UV_BIN}" venv --python "${py311}" "${venv}"
  fi
  if ! "${py}" -c "import torch, torchvision, sam3; from sam3.model_builder import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor" >/dev/null 2>&1; then
    "${UV_BIN}" pip install --python "${py}" \
      --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.7.0 torchvision==0.22.0
    # Keep torch/torchvision pinned while installing sam3 and its deps
    local pin_file="${FASTRUA_STATE_DIR}/tmp/sam3_constraints.txt"
    cat > "${pin_file}" <<'EOF'
torch==2.7.0
torchvision==0.22.0
numpy==1.26.4
EOF
    "${UV_BIN}" pip install --python "${py}" \
      -c "${pin_file}" \
      numpy==1.26.4 pillow timm einops ftfy regex iopath pycocotools hydra-core omegaconf \
      psutil scipy opencv-python-headless scikit-image matplotlib \
      "git+https://github.com/facebookresearch/sam3.git"
  fi
  "${py}" -c "import torch, sam3; from sam3.model_builder import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor; print('sam3 OK:', torch.__version__, 'cuda:', torch.cuda.is_available())"

  if [[ ! -f "${SAM3_WEIGHTS}" ]]; then
    local existing_weights="${REPO_ROOT}/.local_state/gpu/models/sam3.pt"
    if [[ -f "${existing_weights}" ]]; then
      log "Copying immutable sam3.pt weights into ${SAM3_WEIGHTS} (independent copy, zero shared state)..."
      cp "${existing_weights}" "${SAM3_WEIGHTS}.tmp"
      if echo "${SAM3_SHA256}  ${SAM3_WEIGHTS}.tmp" | sha256sum --check --quiet -; then
        mv "${SAM3_WEIGHTS}.tmp" "${SAM3_WEIGHTS}"
      else
        rm -f "${SAM3_WEIGHTS}.tmp"
        log "SHA-256 mismatch on local copy; downloading fresh sam3.pt from ModelScope..."
        curl -fL --retry 3 -C - -o "${SAM3_WEIGHTS}.partial" "${SAM3_MS_URL}"
        mv "${SAM3_WEIGHTS}.partial" "${SAM3_WEIGHTS}"
      fi
    else
      log "Downloading sam3.pt from ModelScope into ${SAM3_WEIGHTS}..."
      curl -fL --retry 3 -C - -o "${SAM3_WEIGHTS}.partial" "${SAM3_MS_URL}"
      mv "${SAM3_WEIGHTS}.partial" "${SAM3_WEIGHTS}"
    fi
  fi
  ls -lh "${SAM3_WEIGHTS}"
}

step_libero() {
  log "=== Step 4/6: Installing isolated Fast-RUA LIBERO-PRO env (${FASTRUA_STATE_DIR}/envs/bench-libero) ==="
  local py311
  py311="$(ensure_py311)"
  VENV="${FASTRUA_STATE_DIR}/envs/bench-libero" \
  DATA_DIR="${FASTRUA_STATE_DIR}/bench-data/libero-pro" \
  BASE_PY="${py311}" \
    bash "${FASTRUA_REPO_DIR}/harness/scripts/setup/setup_libero.sh"
}

step_model() {
  log "=== Step 5/6: Downloading ${MODEL_REPO_MS} into ${MODEL_DIR} ==="
  local py="${FASTRUA_STATE_DIR}/envs/harness/bin/python"
  if [[ -f "${MODEL_DIR}/config.json" ]] && ls "${MODEL_DIR}"/*.safetensors >/dev/null 2>&1; then
    log "Model already present in ${MODEL_DIR}; skipping download."
    return 0
  fi
  mkdir -p "${MODEL_DIR}"
  if ! "${py}" -c "
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download('${MODEL_REPO_MS}', local_dir='${MODEL_DIR}')
"; then
    log "ModelScope download failed; falling back to HuggingFace (${MODEL_REPO_HF})..."
    "${py}" -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL_REPO_HF}', local_dir='${MODEL_DIR}')
"
  fi
  ls -lh "${MODEL_DIR}"
}

step_config() {
  log "=== Step 6/6: Writing ${FASTRUA_STATE_DIR}/config/harness_env.sh ==="
  mkdir -p "${FASTRUA_STATE_DIR}/config" "${FASTRUA_STATE_DIR}/outputs"
  cat > "${FASTRUA_STATE_DIR}/config/harness_env.sh" <<EOF
# Auto-generated machine settings for Fast-RUA (strictly isolated under .fast_rua_state/).
export WORK_DIR="${FASTRUA_STATE_DIR}"
export PYTHON_BIN="${FASTRUA_STATE_DIR}/envs/server/bin/python"
export RUA_HARNESS_PYTHON="${FASTRUA_STATE_DIR}/envs/harness/bin/python"
export SAM3_PYTHON="${FASTRUA_STATE_DIR}/envs/sam3/bin/python"
export SAM3_CHECKPOINT_PATH="${SAM3_WEIGHTS}"
export RUA_HARNESS_LIBERO_PYTHON="${FASTRUA_STATE_DIR}/envs/bench-libero/bin/python"
export RUA_HARNESS_LIBERO_ENV="${FASTRUA_STATE_DIR}/bench-data/libero-pro/env.sh"

# Local inference/eval loopback must never go through HTTP proxy
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="127.0.0.1,localhost,::1"
export PYTHONNOUSERSITE=1
export TMPDIR="${FASTRUA_STATE_DIR}/tmp"
mkdir -p "\$TMPDIR"
EOF
  log "Config written to ${FASTRUA_STATE_DIR}/config/harness_env.sh"
}

STEPS=("$@")
if [[ ${#STEPS[@]} -eq 0 ]]; then
  STEPS=(server harness sam3 libero model config)
fi

for s in "${STEPS[@]}"; do
  case "$s" in
    server)  step_server ;;
    harness) step_harness ;;
    sam3)    step_sam3 ;;
    libero)  step_libero ;;
    model)   step_model ;;
    config)  step_config ;;
    *)
      echo "Unknown step: $s (expected: server | harness | sam3 | libero | model | config)" >&2
      exit 1
      ;;
  esac
done

log "All requested Fast-RUA setup steps completed!"
