#!/bin/bash
# usage: slots_cell_job.sh ARM ROOT ROUND CELLS   one gpuq job = one yunshu server from ROOT (engine verified by --expect-root)
set -u
ARM=$1; ROOT=$2; ROUND=$3; CELLS=$4
eval "$(python3 "$ROOT/python/yunshu_verify/paths.py" --sh)"
MODEL=$YVP_MODELS_PRIMARY/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
OUT=$YVP_BUILD_ROOT/line-qwen4-slots-out/raw/$ARM-$ROUND
WD=$OUT.work
rm -rf "$WD" "$OUT".*; mkdir -p "$WD"
cd "$ROOT" || exit 2
PYTHONPATH="$ROOT/python" "$YVP_PYTHON" "$ROOT/scripts/research/omlx_gap_bench.py" --engine yunshu --model "$MODEL" --mode off \
  --reps 3 --cells "$CELLS" --expect-root "$ROOT" --port 18993 --yunshu-bin "${YVP_PYTHON%/python}/yunshu" --work-dir "$WD" \
  --out "$OUT.result.json" > "$OUT.bench.txt" 2>&1
RC=$?
for L in "$WD"/omlxgap-*/server.log; do [ -f "$L" ] && cp "$L" "$OUT.server.log"; done
rm -rf "$WD"
echo "rc=$RC arm=$ARM round=$ROUND"
exit $RC
