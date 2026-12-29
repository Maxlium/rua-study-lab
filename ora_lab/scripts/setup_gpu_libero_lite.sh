#!/usr/bin/env bash
# Lightweight GPU LIBERO-Pro setup (~10 GB instead of ~114 GB):
# Skips the 66 GB RoboDojo USD assets and ~20 GB Isaac Sim 5.1 SDK while providing
# 100% of what `ora run --env libero` (17-tool GPU surface with SAM3 + Contact-GraspNet
# + cuRobo V2 + TOPP-RA/Ruckig) requires.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../env.sh
source "${REPO_ROOT}/ora_lab/env.sh"

PREFIX="${ORA_GPU_PREFIX}"
mkdir -p "${PREFIX}/sources" "${PREFIX}/envs"

PY311="$(uv python find 3.11)"
echo "[1/4] Using Python 3.11: ${PY311}"

# --- 1. Motion-timing interpreter (~250 MB) ---
TIMING_ENV="${PREFIX}/envs/motion-timing"
if [ ! -x "${TIMING_ENV}/bin/python" ]; then
  echo "[1/4] Creating motion-timing venv ..."
  uv venv --python "${PY311}" "${TIMING_ENV}"
fi
echo "[1/4] Installing motion-timing pins (TOPP-RA + Ruckig) ..."
uv pip install --python "${TIMING_ENV}/bin/python" \
  contourpy==1.3.3 cycler==0.12.1 fonttools==4.68.0 kiwisolver==1.5.1 \
  matplotlib==3.11.2 numpy==1.26.4 packaging==26.3 pillow==13.0.0 \
  pyparsing==3.3.3 python-dateutil==3.0.0 ruckig==0.19.4 \
  scipy==1.17.1 six==1.17.0 toppra==0.6.10 tzdata==2026.6

# --- 2. LIBERO GPU interpreter (~4-5 GB, reuses existing LIBERO-PRO sources/data) ---
LIBERO_ENV="${PREFIX}/envs/libero"
if [ ! -x "${LIBERO_ENV}/bin/python" ]; then
  echo "[2/4] Creating libero GPU venv ..."
  uv venv --python "${PY311}" --seed "${LIBERO_ENV}"
fi
echo "[2/4] Installing Torch 2.7.0+cu128 & LIBERO requirements ..."
uv pip install --python "${LIBERO_ENV}/bin/python" \
  torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "${LIBERO_ENV}/bin/python" \
  -r "${REPO_ROOT}/ORA/ora/environment/backends/libero_pro/installation/requirements-x86_64.txt"

# --- 3. cuRobo V2 source (only third_party/curobo submodule @ d17b54ce, ~50 MB) ---
ROBODOJO_MIN="${PREFIX}/sources/RoboDojo-curobo-only"
DOJO_REV="f57e1633ffed59761bc8e568cfe7530c4b33381c"
CUROBO_REV="d17b54ce32cba095c0b000c4c58777075d11de0e"
if [ ! -d "${ROBODOJO_MIN}/.git" ]; then
  echo "[3/4] Cloning RoboDojo (lightweight, no assets) for third_party/curobo ..."
  GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout --filter=blob:none \
    https://github.com/RoboDojo-Benchmark/RoboDojo.git "${ROBODOJO_MIN}"
  git -C "${ROBODOJO_MIN}" fetch origin "${DOJO_REV}"
  git -C "${ROBODOJO_MIN}" checkout --detach "${DOJO_REV}"
fi
echo "[3/4] Initializing ONLY third_party/curobo submodule ..."
GIT_LFS_SKIP_SMUDGE=1 git -C "${ROBODOJO_MIN}" submodule update --init third_party/curobo
CUROBO_V2_ROOT="${ROBODOJO_MIN}/third_party/curobo"
ACTUAL_REV="$(git -C "${CUROBO_V2_ROOT}" rev-parse HEAD)"
if [ "${ACTUAL_REV}" != "${CUROBO_REV}" ]; then
  echo "ERROR: cuRobo V2 revision mismatch: ${ACTUAL_REV} != ${CUROBO_REV}" >&2
  exit 1
fi
echo "[3/4] Verified cuRobo V2 @ ${ACTUAL_REV}"

# --- 4. cuRobo V2 interpreter (pure Warp, CUROBO_USE_PYBIND=0, no Isaac Sim!) ---
CUROBO_ENV="${PREFIX}/envs/curobo-v2"
if [ ! -x "${CUROBO_ENV}/bin/python" ]; then
  echo "[4/4] Creating curobo-v2 venv ..."
  uv venv --python "${PY311}" --seed "${CUROBO_ENV}"
fi
echo "[4/4] Installing Torch 2.7.0+cu128, warp-lang 1.11.0, and cuRobo V2 (no pybind/nvcc) ..."
uv pip install --python "${CUROBO_ENV}/bin/python" \
  torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "${CUROBO_ENV}/bin/python" \
  "numpy==1.26.4" "scipy==1.15.3" "warp-lang==1.11.0" "packaging==23.0" \
  "setuptools<82" "wheel==0.45.1" "pyyaml" "trimesh" "yourdfpy" "scikit-learn"
CUROBO_USE_PYBIND=0 uv pip install --python "${CUROBO_ENV}/bin/python" \
  --no-build-isolation --no-deps -e "${CUROBO_V2_ROOT}"
# Also resolve any remaining pure-python dependencies of curobo without overriding torch/numpy/warp
CUROBO_USE_PYBIND=0 uv pip install --python "${CUROBO_ENV}/bin/python" \
  --no-build-isolation -e "${CUROBO_V2_ROOT}[cu12]" \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match \
  "torch==2.7.0+cu128" "numpy==1.26.4" "warp-lang==1.11.0" "scipy==1.15.3"

# --- Update ORA/.env (gitignored inside ORA/) ---
LIBERO_ROOT="${REPO_ROOT}/ora-local/sources/LIBERO-PRO-2b910b5b5f53016bef9907632f6f840f1ce2229c"
LIBERO_DATA="${REPO_ROOT}/ora-local/sources/LIBERO-Pro-data-c86fc3b8293185a6f373677018ff3e37f8391602"
ENV_FILE="${REPO_ROOT}/ORA/.env"

python3 - "${ENV_FILE}" "${LIBERO_ENV}/bin/python" "${LIBERO_ROOT}" "${LIBERO_DATA}" \
  "${CUROBO_V2_ROOT}" "${CUROBO_ENV}/bin/python" "${TIMING_ENV}/bin/python" <<'PY'
import sys
from pathlib import Path

env_path = Path(sys.argv[1])
updates = {
    "LIBERO_PRO_PYTHON": sys.argv[2],
    "LIBERO_PRO_ROOT": sys.argv[3],
    "LIBERO_PRO_DATA_ROOT": sys.argv[4],
    "CUROBO_V2_ROOT": sys.argv[5],
    "CUROBO_V2_PYTHON": sys.argv[6],
    "ORA_TIMING_PYTHON": sys.argv[7],
    "MUJOCO_GL": "egl",
    "PYOPENGL_PLATFORM": "egl",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
}
lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []
seen = set()
out = []
for line in lines:
    if "=" in line and not line.lstrip().startswith("#"):
        k = line.split("=", 1)[0].strip()
        if k in updates:
            out.append(f"{k}={updates[k]}")
            seen.add(k)
            continue
    out.append(line)
for k, v in updates.items():
    if k not in seen:
        out.append(f"{k}={v}")
env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"Updated {env_path} with {len(updates)} GPU LIBERO keys.")
PY

echo "DONE! Lightweight GPU LIBERO + cuRobo V2 + motion-timing installed."
