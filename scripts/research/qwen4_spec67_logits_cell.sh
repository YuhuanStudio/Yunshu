#!/bin/bash
# gpuq job: teacher-forced paths vs cold. YV_PY=python YV_MODEL=dir qwen4_spec67_logits_cell.sh TAG BRANCH DEPLOYED OUTDIR
set -euo pipefail
TAG=$1; B=$2; D=$3; OUT=$4
mkdir -p "$OUT/work-$TAG"
export PYTHONPATH=$B/python
exec "${YV_PY:?}" "$B/scripts/research/qwen4_spec67_logits.py" --model "${YV_MODEL:?}" --work "$OUT/work-$TAG" \
  --deployed "$D" --branch "$B" --out "$OUT/$TAG.json" "${@:5}"
