#!/bin/bash
# gpuq job body: cold prefill phase decomposition, one model, one server. prefill_phase_job.sh OUTDIR MODEL [extra profile args...]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
eval "$(python3 "$ROOT/python/yunshu_verify/paths.py" --sh)"  # machine paths: one source
OUT=$1; MODEL=$2; shift 2
export TFB_WORK="$YVP_BUILD_ROOT/tfnew" TFB_YUNSHU_SRC="$ROOT/python" TFB_OUT="$OUT/tfb" TFB_PORT_LAST=18996
export PYTHONPATH="$ROOT/python" TMPDIR="$OUT/tmp"
mkdir -p "$TMPDIR"
cd "$ROOT/scripts/research"
"${YUNSHU_PY:-$YVP_PYTHON}" prefill_phase_profile.py --model "$MODEL" --out "$OUT/phase.json" "$@"
