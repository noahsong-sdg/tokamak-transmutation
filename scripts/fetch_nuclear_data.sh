#!/usr/bin/env bash
# Fetch official prebuilt OpenMC HDF5 nuclear data libraries & fast depletion chains.
# Source URLs: https://openmc.org/data/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${SCRIPT_DIR}/../nuclear-data"
mkdir -p "${DATA_DIR}/chains"

fetch_and_extract() {
  local name="$1"
  local url="$2"
  local archive="${DATA_DIR}/${name}.tar.xz"
  local target_dir="${DATA_DIR}/${name}"
  if [[ -f "${target_dir}/cross_sections.xml" ]]; then
    echo "[skip] ${name} already extracted at ${target_dir}"
    return
  fi
  if [[ ! -f "${archive}" ]]; then
    echo "[download] ${name} ..."
    curl -fSL "${url}" -o "${archive}"
  fi
  echo "[extract] ${archive} ..."
  mkdir -p "${target_dir}"
  tar -xf "${archive}" -C "${target_dir}" --strip-components=1
  rm -f "${archive}"
  echo "[ok] ${target_dir}/cross_sections.xml"
}

fetch_and_extract "jendl-5.0-hdf5" "https://anl.box.com/shared/static/bitsmk1bjkjfj01h4lh29mmlqs1v30bn.xz"
fetch_and_extract "endfb-viii.0-hdf5" "https://anl.box.com/shared/static/uhbxlrx7hvxqw27psymfbhi7bx7s6u6a.xz"
fetch_and_extract "fendl-3.2-hdf5" "https://anl.box.com/shared/static/9f39j516v74h69r65s6l7661k7s41862.xz"

fetch_chain() {
  local fname="$1"
  local url="$2"
  if [[ ! -f "${DATA_DIR}/chains/${fname}" ]]; then
    curl -fSL "${url}" -o "${DATA_DIR}/chains/${fname}"
  fi
}

fetch_chain "chain_jendl5_fast.xml" "https://anl.box.com/shared/static/yw4bsaf86d1vhva42wzurwstlp1ynhe5.xml"
fetch_chain "chain_endfb80_fast.xml" "https://anl.box.com/shared/static/x3kp739hr5upmeqpbwx9zk9ep04fnmtg.xml"

echo "All nuclear data libraries ready in ${DATA_DIR}."
