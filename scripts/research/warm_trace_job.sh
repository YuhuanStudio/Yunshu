#!/bin/bash
# gpuq job: greedy solo / burst8 conc_probe of one MODEL on one source TREE (A/B a branch against main).
# warm_trace_job.sh TREE MODEL TAG OUTDIR [conc_probe args]   (port 18995; the server is killed on exit; fails closed)
set -euo pipefail
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
[ $# -ge 4 ] || { echo "usage: warm_trace_job.sh TREE MODEL TAG OUTDIR [conc_probe args]" >&2; exit 2; }
TREE=$1; MODEL_DIR=$2; TAG=$3; OUT=$4; shift 4
[ -d "$TREE/python/yunshu_engine" ] || { echo "no yunshu tree at $TREE" >&2; exit 2; }
[ -d "$MODEL_DIR" ] || { echo "no model at $MODEL_DIR" >&2; exit 2; }
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
PY="$YVP_PYTHON"
H="$YVP_BUILD_ROOT/agentload-home-$TAG"; mkdir -p "$H" "$OUT"
PORT=18995
export HOME=$H YUNSHU_HOME=$H/.yunshu YUNSHU_APC_DISK=0 YUNSHU_CONSOLE=0 YUNSHU_DEBUG_ROUTES=1 YUNSHU_AUTH_DISABLED=true PYTHONPATH=$TREE/python
"$PY" "$SCRIPTS/${SERVE:-warm_trace_serve.py}" serve -m "$MODEL_DIR" --port $PORT > "$OUT/server-$TAG.log" 2>&1 &
SRV=$!
trap 'kill -9 $SRV 2>/dev/null; wait $SRV 2>/dev/null || true; rm -rf "${H:?}/.yunshu/cache"' EXIT
for i in $(seq 1 360); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $SRV 2>/dev/null || { echo "server died" >&2; tail -20 "$OUT/server-$TAG.log" >&2; exit 1; }; sleep 2; done
curl -sf http://127.0.0.1:$PORT/health >/dev/null
MODEL=$(curl -s http://127.0.0.1:$PORT/v1/models | "$PY" -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
"$PY" "$SCRIPTS/warm_matrix_probe.py" --url http://127.0.0.1:$PORT --model "$MODEL" --out "$OUT/matrix-$TAG.json" --tokenizer "$MODEL_DIR" "$@"
grep -a -E "Split-invariant prefill engaged|split prefill attention engaged" "$OUT/server-$TAG.log" | tail -4 || true
echo "complete: true"
