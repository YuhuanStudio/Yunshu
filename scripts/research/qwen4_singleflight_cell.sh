#!/bin/bash
# gpuq job: same-prefix concurrency cells. YV_PY=python YV_MODEL=dir qwen4_singleflight_cell.sh TAG TREE OUTDIR [CELLS]  (SPEC-74)
set -euo pipefail
TAG=$1; T=$2; OUT=$3
mkdir -p "$OUT/work-$TAG"
export PYTHONPATH=$T/python
exec "${YV_PY:?}" "$(dirname "$0")/qwen4_singleflight.py" --model "${YV_MODEL:?}" --work "$OUT/work-$TAG" \
  ${4:+--cells "$4"} --out "$OUT/$TAG.json"
