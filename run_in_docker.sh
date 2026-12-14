#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${MARATHON_NEUTRONICS_IMAGE:-marathon-neutronics:latest}"

docker run --rm \
  -v "${SCRIPT_DIR}:/workspace" \
  -w /workspace \
  "${IMAGE}" \
  "$@"
