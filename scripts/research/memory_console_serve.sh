#!/bin/bash
# m3run job: serve the model $M3_MODELS/NAME on 127.0.0.1:18996 under a bursty chat load for SECONDS, so a console capture can reach it over
# an ssh tunnel (scripts/research/memory_console_job.sh does the same locally under gpuq). Stops everything on exit.
set -euo pipefail
MODEL_DIR=$M3_MODELS/$1; SECONDS_UP=${2:-600}
PORT=18996
export YUNSHU_APC_DISK=0 YUNSHU_DEBUG_ROUTES=1 YUNSHU_AUTH_DISABLED=true
python -m yunshu_cli serve -m "$MODEL_DIR" --port $PORT > server.log 2>&1 &
SRV=$!
LOAD=
trap 'kill -9 $SRV $LOAD 2>/dev/null; wait 2>/dev/null || true' EXIT
for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $SRV 2>/dev/null || { tail -20 server.log >&2; exit 1; }; sleep 2; done
MODEL=$(curl -s http://127.0.0.1:$PORT/v1/models | python -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
echo "MODEL=$MODEL"
python - "$PORT" "$MODEL" <<'PYEOF' &
import asyncio, json, sys, urllib.request
port, model = sys.argv[1:3]
def one(i):
    body = json.dumps({"model": model, "max_tokens": 200, "stream": False,
        "messages": [{"role": "user", "content": f"Write a long story number {i} about a lighthouse keeper."}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=300).read()
async def main():
    loop = asyncio.get_running_loop()
    for burst in range(200):
        await asyncio.gather(*[loop.run_in_executor(None, one, burst * 8 + k) for k in range(8)])
        await asyncio.sleep(2)
asyncio.run(main())
PYEOF
LOAD=$!
sleep "$SECONDS_UP"
echo "complete: true"
