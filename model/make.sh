#!/usr/bin/env bash
# Make the model from RAM++'s own files, pinned by checksum in versions.env.
# Writes ram.onnx (0.9 GB, 8-bit weights), labels.tsv and the authors'
# LICENSE to OUTDIR, and compares the first two with SHA256SUMS.
#
# Usage: model/make.sh OUTDIR
# Needs: podman or docker, curl, git, an x86-64 machine with 16 GB of memory,
#        and 12 GB of disk in TMPDIR (default /var/tmp).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=model/versions.env
source "${here}/versions.env"

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[[ $# -eq 1 ]] || die "usage: $0 OUTDIR"
[[ "$(uname -m)" == x86_64 ]] || die "needs an x86-64 machine (requirements.txt pins its packages)"
for tool in curl git; do
  command -v "${tool}" >/dev/null || die "${tool} not found"
done
if command -v podman >/dev/null; then
  # Root in the container is the person who runs this.
  run=(podman run --rm --security-opt label=disable)
elif command -v docker >/dev/null; then
  run=(docker run --rm --security-opt label=disable --user "$(id -u):$(id -g)")
else
  die "neither podman nor docker found"
fi
mkdir -p "$1"
out="$(cd "$1" && pwd)"
for file in ram.onnx labels.tsv LICENSE; do
  [[ ! -e "${out}/${file}" ]] || die "${out}/${file} exists already"
done

work="$(mktemp --directory --tmpdir="${TMPDIR:-/var/tmp}")"
trap 'rm -rf -- "${work}"' EXIT

# fetch URL FILE SHA256
fetch() {
  curl --fail --silent --show-error --location --retry 3 --output "$2" "$1"
  printf '%s  %s\n' "$3" "$2" | sha256sum --check --quiet || die "$1 is not the pinned file"
}

echo "Fetching the model (3 GB)"
fetch "${MODEL_URL}" "${work}/model.pth" "${MODEL_SHA256}"
mkdir "${work}/bert" "${work}/out"
for file in "${!BERT_SHA256[@]}"; do
  fetch "${BERT_URL}/${file}" "${work}/bert/${file}" "${BERT_SHA256[${file}]}"
done
# The commit is the pin: a fetch by hash gets exactly that tree.
git init --quiet "${work}/src"
git -C "${work}/src" fetch --quiet --depth=1 "${RAM_REPOSITORY_URL}" "${RAM_COMMIT}"
git -C "${work}/src" checkout --quiet --detach FETCH_HEAD
cp "${here}/convert.py" "${here}/requirements.txt" "${work}/"

echo "Converting"
# The model's file is a Python pickle, which can run code when it is loaded.
# So the packages are installed first, and the step that loads it has no
# network and sees nothing but the work directory.
"${run[@]}" --volume "${work}:/work" --env HOME=/tmp "${PYTHON_IMAGE}" \
  pip install --quiet --root-user-action=ignore --disable-pip-version-check --no-cache-dir \
  --only-binary :all: --require-hashes --requirement /work/requirements.txt --target /work/python
"${run[@]}" --network none --volume "${work}:/work" --env HOME=/tmp \
  --env PYTHONPATH=/work/python --env HF_HUB_OFFLINE=1 "${PYTHON_IMAGE}" \
  python /work/convert.py /work /work/out

mv "${work}/out/ram.onnx" "${work}/out/labels.tsv" "${work}/src/LICENSE" "${out}/"
cd "${out}"
sha256sum ram.onnx labels.tsv
sha256sum --check --quiet "${here}/SHA256SUMS" ||
  die "the files work, but are not the ones in SHA256SUMS"
