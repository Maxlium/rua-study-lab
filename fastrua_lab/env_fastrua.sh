#!/usr/bin/env bash
# Dedicated environment isolation for Fast-RUA ONLY.
# Completely separated from ORA's `.local_state/` and `$HOME`.

RUA_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RUA_REPO_ROOT

export FASTRUA_STATE_DIR="${RUA_REPO_ROOT}/.fast_rua_state"
export FASTRUA_REPO_DIR="${RUA_REPO_ROOT}/Fast-RUA"
mkdir -p \
  "${FASTRUA_STATE_DIR}/envs" \
  "${FASTRUA_STATE_DIR}/cache/uv" \
  "${FASTRUA_STATE_DIR}/cache/pip" \
  "${FASTRUA_STATE_DIR}/cache/huggingface" \
  "${FASTRUA_STATE_DIR}/cache/torch" \
  "${FASTRUA_STATE_DIR}/cache/triton" \
  "${FASTRUA_STATE_DIR}/cache/vllm" \
  "${FASTRUA_STATE_DIR}/share" \
  "${FASTRUA_STATE_DIR}/config" \
  "${FASTRUA_STATE_DIR}/models" \
  "${FASTRUA_STATE_DIR}/datasets" \
  "${FASTRUA_STATE_DIR}/outputs" \
  "${FASTRUA_STATE_DIR}/tmp"

# Keep Fast-RUA completely isolated from any active ORA/Conda virtualenvs
unset VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH

# Redirect all XDG / Python / ML caches strictly inside `.fast_rua_state/`
export XDG_CONFIG_HOME="${FASTRUA_STATE_DIR}/config"
export XDG_CACHE_HOME="${FASTRUA_STATE_DIR}/cache"
export XDG_DATA_HOME="${FASTRUA_STATE_DIR}/share"
export UV_CACHE_DIR="${FASTRUA_STATE_DIR}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${FASTRUA_STATE_DIR}/envs/uv-python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_NO_CONFIG=1
export UV_TOOL_DIR="${FASTRUA_STATE_DIR}/cache/uv_tools"
export UV_CREDENTIALS_DIR="${FASTRUA_STATE_DIR}/cache/uv_credentials"
export UV_HTTP_TIMEOUT=300
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="${FASTRUA_STATE_DIR}/cache/pip"
export HF_HOME="${FASTRUA_STATE_DIR}/cache/huggingface"
export MODELSCOPE_CACHE="${FASTRUA_STATE_DIR}/cache/modelscope"
export TORCH_HOME="${FASTRUA_STATE_DIR}/cache/torch"
export TRITON_CACHE_DIR="${FASTRUA_STATE_DIR}/cache/triton"
export VLLM_CACHE_ROOT="${FASTRUA_STATE_DIR}/cache/vllm"
export FLASHINFER_WORKSPACE_BASE="${FASTRUA_STATE_DIR}/cache/flashinfer"
export TORCHINDUCTOR_CACHE_DIR="${FASTRUA_STATE_DIR}/cache/torchinductor"
export TMPDIR="${FASTRUA_STATE_DIR}/tmp"
export WORK_DIR="${FASTRUA_STATE_DIR}"
export RUA_HARNESS_ENV="${FASTRUA_STATE_DIR}/config/harness_env.sh"

_FASTRUA_CU13="${FASTRUA_STATE_DIR}/envs/server/lib/python3.12/site-packages/nvidia/cu13"
if [[ -d "${_FASTRUA_CU13}/bin" ]]; then
  export CUDA_HOME="${_FASTRUA_CU13}"
  export PATH="${_FASTRUA_CU13}/bin:${FASTRUA_STATE_DIR}/envs/server/bin:${PATH}"
fi

# Always bypass proxy for local loopback services (vLLM, SAM3, etc.)
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,${NO_PROXY}}"
export no_proxy="${NO_PROXY}"
