#!/bin/bash
# gpuq job: the SPEC-67 paths on a real server. YV_PY=python YV_MODEL=dir qwen4_spec67_cell.sh TAG TREE OUTDIR [CTX]
set -euo pipefail
TAG=$1; T=$2; OUT=$3; CTX=${4:-65536}
mkdir -p "$OUT/work-$TAG"
export PYTHONPATH=$T/python
exec "${YV_PY:?}" "$(dirname "$0")/qwen4_spec67_paths.py" --model "${YV_MODEL:?}" --work "$OUT/work-$TAG" --ctx "$CTX" --out "$OUT/$TAG.json"
