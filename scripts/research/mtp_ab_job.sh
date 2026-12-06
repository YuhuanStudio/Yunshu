#!/bin/sh
# usage: mtp_ab_job.sh SNAPSHOT_DIR ARM ROUND CELLS  (one gpuq job = one yunshu server, MTP mode)
eval "$(PYTHONPATH=python python3 -m yunshu_verify.paths --sh)"
S=$1; ARM=$2; ROUND=$3; CELLS=$4
B=$YVP_BUILD_ROOT
MODEL=$YVP_MODELS_PRIMARY/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
OUT=$B/line-qwen4-mtp-out/ab/$ARM-$ROUND
WD=$OUT.work
PY=$YVP_PYTHON
BIN=$(dirname $YVP_PYTHON)/yunshu
mkdir -p $B/line-qwen4-mtp-out/ab; rm -rf "$WD" "$OUT".*; mkdir -p "$WD"
ENVARG=""; [ "${5:-mtp}" = off ] && ENVARG="--env YUNSHU_DRAFT=off"
cd "$S" || exit 2
PYTHONPATH="$S/python" "$PY" -c "import yunshu_engine,sys;print('engine file:', yunshu_engine.__file__)" | tee "$OUT.engine.txt"
grep -q "$S/python" "$OUT.engine.txt" || { echo "engine path mismatch"; exit 3; }
PYTHONPATH="$S/python" "$PY" "$S/scripts/research/omlx_gap_bench.py" --engine yunshu --model "$MODEL" --mode ${5:-mtp} $ENVARG \
  --reps 3 --cells "$CELLS" --port 18994 --yunshu-bin "$BIN" --work-dir "$WD" \
  --out "$OUT.result.json" > "$OUT.bench.txt" 2>&1
RC=$?
for L in "$WD"/omlxgap-*/server.log; do [ -f "$L" ] && cp "$L" "$OUT.server.log"; done
if [ "${5:-mtp}" = off ]; then grep -aq "draft=off" "$OUT.server.log" || { echo "draft=off NOT in server log"; exit 4; }; fi
rm -rf "$WD"
echo "rc=$RC arm=$ARM round=$ROUND"
exit $RC
