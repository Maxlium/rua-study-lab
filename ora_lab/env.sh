#!/usr/bin/env bash
# Repo-local environment isolation: keeps all keys, caches, runtimes, and outputs
# strictly inside /data/maxlium/RUA_test (nothing written to $HOME).

RUA_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RUA_REPO_ROOT

export RUA_STATE_DIR="${RUA_REPO_ROOT}/.local_state"
mkdir -p \
  "${RUA_STATE_DIR}/config/ora" \
  "${RUA_STATE_DIR}/cache/uv" \
  "${RUA_STATE_DIR}/cache/pip" \
  "${RUA_STATE_DIR}/cache/npm" \
  "${RUA_STATE_DIR}/cache/huggingface" \
  "${RUA_STATE_DIR}/cache/torch" \
  "${RUA_STATE_DIR}/cache/triton" \
  "${RUA_STATE_DIR}/share" \
  "${RUA_STATE_DIR}/outputs" \
  "${RUA_STATE_DIR}/workspace" \
  "${RUA_STATE_DIR}/cell/approvals" \
  "${RUA_STATE_DIR}/tmp"

# Local Node.js 22.20.0
export PATH="${RUA_REPO_ROOT}/tools/node/bin:${PATH}"
export ORA_NODE="${RUA_REPO_ROOT}/tools/node/bin/node"

# XDG & package caches (all inside repo)
export XDG_CONFIG_HOME="${RUA_STATE_DIR}/config"
export XDG_CACHE_HOME="${RUA_STATE_DIR}/cache"
export XDG_DATA_HOME="${RUA_STATE_DIR}/share"
export UV_CACHE_DIR="${RUA_STATE_DIR}/cache/uv"
export UV_HTTP_TIMEOUT=300
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="${RUA_STATE_DIR}/cache/pip"
export npm_config_cache="${RUA_STATE_DIR}/cache/npm"
export HF_HOME="${RUA_STATE_DIR}/cache/huggingface"
export TORCH_HOME="${RUA_STATE_DIR}/cache/torch"
export TRITON_CACHE_DIR="${RUA_STATE_DIR}/cache/triton"
export TMPDIR="${RUA_STATE_DIR}/tmp"

# Always bypass HTTP/SOCKS proxies for loopback services (SAM3, GraspNet, cell board, vLLM)
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,${NO_PROXY}}"
export no_proxy="${NO_PROXY}"

# ORA keys, config, simulator root, outputs, and real-cell runtime state
export ORA_CONFIG_HOME="${RUA_STATE_DIR}/config/ora"
export ORA_LOCAL_ROOT="${RUA_REPO_ROOT}/ora-local"
export ORA_GPU_PREFIX="${RUA_STATE_DIR}/gpu"
export ORA_OUTPUTS_ROOT="${RUA_STATE_DIR}/outputs"
export ORA_WORKSPACE_ROOT="${RUA_STATE_DIR}/workspace"
export ORA_HOSTS_DIR="${RUA_REPO_ROOT}/ora_lab/config/hosts"
export ORA_CELL_LOCK="${RUA_STATE_DIR}/cell/cell.lock"
export ORA_CELL_APPROVALS="${RUA_STATE_DIR}/cell/approvals"
export ORA_CELL_ALERTS="${RUA_STATE_DIR}/cell/alerts.json"
