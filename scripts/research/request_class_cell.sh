#!/bin/bash
# gpuq job: interactive chat beside a running batch. YV_PY=python YV_MODEL=dir request_class_cell.sh TAG TREE OUTDIR
set -euo pipefail
TAG=$1; T=$2; OUT=$3
mkdir -p "$OUT/work-$TAG"
export PYTHONPATH=$T/python
exec "${YV_PY:?}" "$(dirname "$0")/request_class_served.py" --model "${YV_MODEL:?}" --work "$OUT/work-$TAG" --out "$OUT/$TAG.json"
