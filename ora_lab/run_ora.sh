#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"
if [ -f "${SCRIPT_DIR}/ORA/.env" ]; then
  while IFS='=' read -r k v; do
    case "$k" in
      ''|'#'*) continue ;;
    esac
    if [ -z "${!k+x}" ]; then
      export "${k}=${v}"
    fi
  done < "${SCRIPT_DIR}/ORA/.env"
fi
cd "${SCRIPT_DIR}/ORA"
exec ./scripts/ora "$@"
