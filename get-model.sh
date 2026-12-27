#!/usr/bin/env bash
# Download the model (0.9 GB) from this project's releases and check it.
# model/make.sh makes the same two files from the authors' own.
#
# Usage: ./get-model.sh [DIR]   (default: model-files)
# Needs: bash, curl and sha256sum.
set -euo pipefail

RELEASE=https://github.com/logic/photo-tagger/releases/download/model-1

pins="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/model/SHA256SUMS"
mkdir -p "${1:-model-files}"
cd "${1:-model-files}"
while read -r sha256 name; do
  if printf '%s  %s\n' "${sha256}" "${name}" | sha256sum --check --status 2>/dev/null; then
    echo "${name}: here already"
    continue
  fi
  echo "${name}: downloading"
  curl --fail --progress-bar --location --retry 3 --output "${name}.part" "${RELEASE}/${name}"
  printf '%s  %s\n' "${sha256}" "${name}.part" | sha256sum --check --status || {
    rm -f -- "${name}.part"
    echo "error: ${name} has the wrong checksum" >&2
    exit 1
  }
  mv -- "${name}.part" "${name}"
done <"${pins}"
chmod a+r ram.onnx labels.tsv
