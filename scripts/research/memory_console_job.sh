#!/bin/bash
# gpuq job: a real small-model engine under a bursty chat load while the console memory panel is captured.
# memory_console_job.sh TREE MODEL OUTDIR     (port 18996; the server is stopped on exit; fails closed)
set -euo pipefail
TREE=$1; MODEL_DIR=$2; OUT=$3
eval "$(python3 "$TREE/python/yunshu_verify/paths.py" --sh)"  # machine paths: one source
PY=$YVP_PYTHON
H=$YVP_BUILD_ROOT/memory-console-home; mkdir -p "$H" "$OUT"
PORT=18996
export HOME=$H YUNSHU_HOME=$H/.yunshu YUNSHU_APC_DISK=0 YUNSHU_DEBUG_ROUTES=1 YUNSHU_AUTH_DISABLED=true PYTHONPATH=$TREE/python
"$PY" -m yunshu_cli serve -m "$MODEL_DIR" --port $PORT > "$OUT/server.log" 2>&1 &
SRV=$!
trap 'kill -9 $SRV $LOAD 2>/dev/null; wait 2>/dev/null || true' EXIT
LOAD=
for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $SRV 2>/dev/null || { tail -20 "$OUT/server.log" >&2; exit 1; }; sleep 2; done
MODEL=$(curl -s http://127.0.0.1:$PORT/v1/models | "$PY" -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
"$PY" - "$PORT" "$MODEL" <<'PYEOF' &
import asyncio, json, sys, urllib.request
port, model = sys.argv[1:3]
def one(i):
    body = json.dumps({"model": model, "max_tokens": 200, "stream": False,
        "messages": [{"role": "user", "content": f"Write a long story number {i} about a lighthouse keeper."}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=300).read()
async def main():
    loop = asyncio.get_running_loop()
    for burst in range(40):
        await asyncio.gather(*[loop.run_in_executor(None, one, burst * 8 + k) for k in range(8)])
        await asyncio.sleep(2)
asyncio.run(main())
PYEOF
LOAD=$!
cd "$TREE/frontend"
node scripts/memory-shots.mjs --base http://127.0.0.1:$PORT --model "$MODEL" --out "$OUT" --tag live
echo "complete: true"
