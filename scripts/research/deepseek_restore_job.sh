#!/bin/bash
# Submit the DeepSeek-V4-Flash APC restore == plain job (MA-I3 DeepSeek row) through gpuq.
# Usage: deepseek_restore_job.sh WORK_DIR [LABEL_SUFFIX]
#   WORK_DIR   a fresh, not yet existing directory on Micron (e.g. <micron-dir>/yunshu-work/mem3-dsv4-20261117)
#   LABEL_SUFFIX optional; the gpuq label is io-mem-3-dsv4-restore-<suffix or timestamp> and must be unique.
# Gate: apc_variant_restore.py exits nonzero on any failed check (VERDICT FAIL). Nothing is run here outside gpuq.
set -euo pipefail
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=$YVP_MODELS_SECONDARY/Jundot/DeepSeek-V4-Flash-0731-oQ2e-mtp
PY=$YVP_PYTHON
GPUQ="$ROOT/scripts/dev/gpuq"
export GPUQ_DIR=$YVP_GPUQ_DIR

WORK=${1:?usage: deepseek_restore_job.sh WORK_DIR [LABEL_SUFFIX]}
SUFFIX=${2:-$(date +%Y%m%d-%H%M%S)}
MICRON=$(dirname "$YVP_MODELS_SECONDARY")
case "$WORK" in
  "$MICRON"/*) ;;
  *) echo "WORK_DIR must be on $MICRON (external disks only)"; exit 1 ;;
esac
test ! -e "$WORK" || { echo "WORK_DIR already exists; choose a fresh directory"; exit 1; }
test -f "$MODEL/config.json" || { echo "model not found: $MODEL"; exit 1; }
git -C "$ROOT" diff --quiet HEAD -- python scripts/research || { echo "source tree is dirty"; exit 1; }

mkdir -p "$WORK"
exec "$GPUQ" run --label "io-mem-3-dsv4-restore-$SUFFIX" --timeout 150 --mem-gb 112 -- \
  env PYTHONPATH="$ROOT/python" PYTHONDONTWRITEBYTECODE=1 \
  "$PY" "$ROOT/scripts/research/apc_variant_restore.py" --model "$MODEL" --work "$WORK"
