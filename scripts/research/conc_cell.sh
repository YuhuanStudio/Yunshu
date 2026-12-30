#!/bin/bash
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# One concurrency cell: serve the 27B (draft arm), run conc_probe scenarios, kill the server.
# usage: conc_cell.sh TAG ARM(off|default) CTX_CHARS TOKENS SCENARIOS [LOGLEVEL]
set -euo pipefail
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
TAG=$1; ARM=$2; CTX=$3; TOK=$4; ONLY=$5; LVL=${6:-INFO}
WT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$YVP_BUILD_ROOT/concfix/out; mkdir -p "$OUT"
H=$YVP_BUILD_ROOT/concfix/home-$TAG; mkdir -p "$H"
PORT=${PORT:-18995}
PY=$YVP_PYTHON
export TMPDIR=$YVP_BUILD_ROOT/tmp/concfix
EXTRA=()
[ "$ARM" = off ] && EXTRA=(YUNSHU_DRAFT=off)
env ${ENVX:-} HOME=$H YUNSHU_HOME=$H/.yunshu YUNSHU_APC_DISK=0 YUNSHU_CONSOLE=0 YUNSHU_OBSERVE=1 YUNSHU_LOG_LEVEL=$LVL \
  ${EXTRA[@]+"${EXTRA[@]}"} PYTHONPATH=$WT/python \
  "$PY" -m yunshu_verify.hermetic --keep YUNSHU_APC_DISK --keep YUNSHU_CONSOLE --keep YUNSHU_DRAFT --keep YUNSHU_HOME --keep YUNSHU_LOG_LEVEL --keep YUNSHU_OBSERVE --keep HOME -- "$PY" -m yunshu_cli serve -m ${MODEL_DIR:-$YVP_MODELS_PRIMARY/Jundot/Qwen3.8-27B-oQ4e-mtp} --port $PORT > "$OUT/server-$TAG.log" 2>&1 &
SRV=$!
( while kill -0 $SRV 2>/dev/null; do echo "$(date +%s) rss_kb=$(ps -o rss= -p $SRV | tr -d ' ') $(sysctl -n vm.swapusage | tr -s ' ' | tr '\n' ' ') pressure_free=$(memory_pressure 2>/dev/null | grep -o 'free percentage: [0-9]*%' | tr -d '\n')"; sleep 5; done > "$OUT/mem-$TAG.log" 2>&1 ) &
SAMP=$!
trap 'kill -9 $SRV $SAMP 2>/dev/null; rm -rf "${H:?}/.yunshu/cache"' EXIT
for i in $(seq 1 240); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:$PORT/health >/dev/null
MODEL=$(curl -s http://127.0.0.1:$PORT/v1/models | "$PY" -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+3? Reply with the number only.\"}],\"max_tokens\":24,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" | "$PY" -c 'import json,sys;print("sanity:",json.load(sys.stdin)["choices"][0]["message"])'
"$PY" "$WT/scripts/research/conc_probe.py" --url http://127.0.0.1:$PORT --model "$MODEL" \
  --out "$OUT/$TAG.jsonl" --tokens $TOK --ctx-chars $CTX --join ${JOIN:-15} --only "$ONLY"
echo "complete: true"
