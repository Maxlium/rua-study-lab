#!/usr/bin/env bash
# Dedicated environment isolation for Fast-RUA ONLY.
# Completely separated from ORA's `.local_state/` and `$HOME`.

RUA_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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

# Redirect all XDG / Python / ML caches strictly inside `.fast_rua_state/`
export XDG_CONFIG_HOME="${FASTRUA_STATE_DIR}/config"
export XDG_CACHE_HOME="${FASTRUA_STATE_DIR}/cache"
export XDG_DATA_HOME="${FASTRUA_STATE_DIR}/share"
export UV_CACHE_DIR="${FASTRUA_STATE_DIR}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${FASTRUA_STATE_DIR}/share/uv/python"
export UV_HTTP_TIMEOUT=300
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="${FASTRUA_STATE_DIR}/cache/pip"
export HF_HOME="${FASTRUA_STATE_DIR}/cache/huggingface"
export TORCH_HOME="${FASTRUA_STATE_DIR}/cache/torch"
export TRITON_CACHE_DIR="${FASTRUA_STATE_DIR}/cache/triton"
export VLLM_CACHE_ROOT="${FASTRUA_STATE_DIR}/cache/vllm"
export TMPDIR="${FASTRUA_STATE_DIR}/tmp"
export WORK_DIR="${FASTRUA_STATE_DIR}/outputs"

# Always bypass proxy for local loopback services (vLLM, SAM3, etc.)
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,${NO_PROXY}}"
export no_proxy="${NO_PROXY}"
