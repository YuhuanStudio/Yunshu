#!/bin/bash
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# SPEC-51 deploy check (lead 12-18 ruling, tightened by ruling 2): serve the shipped tree with
# DEFAULT flags and run the production deploy-check prompt — 查詢今日台北天氣 with
# chat_template_kwargs enable_thinking=false and web_search_options, temperature 0 — which MUST
# (lead 12-18 18:2x) call web_search AND return a NON-EMPTY answer that uses the results (a
# temperature-like value), with the answer round completed (finish_reason stop, never the
# 8-searches-into-finish=length-with-0-chars bug class). Paid-off window: the six paid providers
# stay disabled, provider mode auto, zero paid calls before AND after.
#
#   bash scripts/research/s51_deploy_check.sh [port]
#
# One gpuq job; the evidence lands in $OUTDIR/deploy-check.json (+ deploy-check.ok on pass);
# earlier evidence is moved aside as .stale-* so every run is a fresh pass.
set -u
export PYTHONPATH="$(cd "$(dirname "$0")/../.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}"
PORT="${1:-18994}"
ROOT="$(pwd)"
# MS-152: research scripts name no machine paths — resolve them from paths.py.
eval "$(python3 "$ROOT/python/yunshu_verify/paths.py" --sh)"
MODEL="$YVP_MODELS_PRIMARY/mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
OUTDIR="$YVP_BUILD_ROOT/rsi/s51"
SRV_LOG="$OUTDIR/serve_deploy_check.log"
PY="$ROOT/.venv/bin/python"
mkdir -p "$OUTDIR/apc"
for f in "$OUTDIR/deploy-check.json" "$OUTDIR/deploy-check.ok"; do
  [ -f "$f" ] && mv "$f" "$f.stale-$(date +%m%d-%H%M%S)"
done

EXTRA=(
  # loopback-only measurement server, no credentials (same dev opt-in as s51_serve_measure.sh)
  YUNSHU_AUTH_DISABLED=true
  # never write into production's APC cache or the shared health snapshot
  YUNSHU_APC_DISK_DIR="$OUTDIR/apc"
  YUNSHU_WEB_SEARCH_HEALTH_FILE="$OUTDIR/websearch-health-deploycheck.json"
  # PAID-OFF window: auto mode + the six paid providers disabled, name for name as PAID
  YUNSHU_WEB_SEARCH_PROVIDER=auto
  YUNSHU_WEB_SEARCH_DISABLED=tavily,brave,exa,serper,perplexity,mojeek
)

touch "$SRV_LOG"
env -u YUNSHU_AUTH_TOKEN ${EXTRA[@]+"${EXTRA[@]}"} \
  "$PY" -m yunshu_verify.hermetic --keep YUNSHU_APC_DISK_DIR --keep YUNSHU_AUTH_DISABLED --keep YUNSHU_WEB_SEARCH_DISABLED --keep YUNSHU_WEB_SEARCH_HEALTH_FILE --keep YUNSHU_WEB_SEARCH_PROVIDER -- "$PY" -m yunshu_cli serve --host 127.0.0.1 --port "$PORT" --no-console \
    --startup-timeout 900 --model "$MODEL" >"$SRV_LOG" 2>&1 &
SRV=$!
echo "server pid $SRV (deploy check, port $PORT), log $SRV_LOG"

# Readiness: the serve log is the source of truth, scanned with bash builtins; the heartbeat keeps
# the job log growing every 15 s so gpuq's stall rule cannot reap a healthy load (s51 lesson).
ready=0
hb=0
while [ "${SECONDS:-0}" -lt 1500 ]; do
  if ! kill -0 "$SRV" 2>/dev/null; then
    echo "server died during load; serve log tail:"
    tail -40 "$SRV_LOG"
    exit 1
  fi
  running=0
  while IFS= read -r line; do
    case "$line" in
      *"Uvicorn running"*) running=1 ;;
    esac
  done < "$SRV_LOG"
  if [ "$running" = 1 ]; then ready=1; break; fi
  if [ $((SECONDS - hb)) -ge 15 ]; then
    hb=$SECONDS
    echo "still loading... ${SECONDS}s (server pid $SRV alive)"
  fi
  sleep 5
done
if [ "$ready" != 1 ]; then
  echo "server not ready in 25 min"; kill "$SRV" 2>/dev/null; exit 1
fi
echo "server listening on $PORT after ${SECONDS}s"

# warm request (the first request carries the route's lazy imports) + served model id
"$PY" - <<EOF || { echo "warm request failed"; tail -40 "$SRV_LOG"; kill "$SRV" 2>/dev/null; exit 1; }
import json, urllib.request
def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.load(r)
model = get("http://127.0.0.1:$PORT/v1/models")["data"][0]["id"]
open("$OUTDIR/model_id-deploycheck.txt", "w").write(model)
body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}],
                   "max_tokens": 1, "stream": False}).encode()
req = urllib.request.Request("http://127.0.0.1:$PORT/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    pass
EOF
echo "warm request ok"

# the deploy check itself: env canary, provider snapshot, the prompt, the assert, paid-zero-after
if ! ps eww "$SRV" | grep -q "YUNSHU_WEB_SEARCH_DISABLED=tavily,brave,exa,serper,perplexity,mojeek"; then
  echo "deploy check: the server env lacks the paid-off DISABLED value"
  tail -20 "$SRV_LOG"; kill "$SRV" 2>/dev/null; exit 1
fi
"$PY" - <<EOF || { echo "DEPLOY CHECK FAILED"; tail -40 "$SRV_LOG"; kill "$SRV" 2>/dev/null; exit 1; }
import json, urllib.request
BASE = "http://127.0.0.1:$PORT"
PAID = ("tavily", "brave", "exa", "serper", "perplexity", "mojeek")

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return json.load(r)

def paid_problems(snap):
    bad = []
    for row in snap["providers"]:
        if row["id"] in PAID:
            h = row.get("health") or {}
            if not row.get("disabled") or (h.get("requests") or 0) > 0:
                bad.append((row["id"], row.get("disabled"), h.get("requests")))
    return bad

snap = get("/v1/yunshu/search/providers")
assert snap["mode"] == "auto", f"provider mode {snap['mode']!r} != auto"
bad = paid_problems(snap)
assert not bad, f"paid providers not disabled/zero before the check: {bad}"

model = open("$OUTDIR/model_id-deploycheck.txt").read().strip()
# the production deploy check's exact shape: the prompt, web_search_options, thinking off, and
# NO max_tokens (the 12-17 lesson: a cap cuts the tool loop mid-flight)
body = {"model": model,
        "messages": [{"role": "user", "content": "查詢今日台北天氣"}],
        "web_search_options": {},
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "stream": False}
req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    out = json.load(r)

# THE asserts (lead 12-18 ruling 2): the message must call web_search AND return a non-empty
# answer that uses the results — for a Taipei weather query, a temperature-like value — with the
# answer round completed (finish stop; the bug class was 8 searches into finish=length with 0
# chars). Structural evidence: x_yunshu entries (the searches the server executed for this message).
import re
TEMP_RE = re.compile(r"\d+\s*(?:°|度|\b[cF]\b|degre|cels|華氏)", re.IGNORECASE)
searched = (out.get("x_yunshu") or {}).get("web_search") or []
bad_after = paid_problems(get("/v1/yunshu/search/providers"))
assert not bad_after, f"PAID CALL DETECTED after the deploy check: {bad_after}"
text = ((out["choices"][0]["message"].get("content")) or "").strip()
finish = out["choices"][0].get("finish_reason")
temp_found = bool(TEMP_RE.search(text))
citation_found = bool(re.search(r"\[\d+\]", text))
evidence = {"model": model, "thinking": "off", "web_search_entries": searched,
            "finish_reason": finish, "content_chars": len(text),
            "temperature_found": temp_found, "citation_found": citation_found,
            "content_head": text[:400]}
open("$OUTDIR/deploy-check.json", "w").write(json.dumps(evidence, ensure_ascii=False, indent=1))
assert searched, (
    f"DEPLOY CHECK FAILED: no web_search call for 查詢今日台北天氣 with enable_thinking=false "
    f"(reply {len(text)} chars: {text[:120]!r})")
assert text, (
    "DEPLOY CHECK FAILED: empty answer — the tool loop must end on an answer round "
    "(lead 12-18 ruling 2: finish=length with 0 chars is worse than no search)")
assert temp_found, (
    f"DEPLOY CHECK FAILED: the {len(text)}-char answer has no temperature-like value — it must "
    f"use the search results (head: {text[:120]!r})")
assert finish == "stop", (
    f"DEPLOY CHECK FAILED: finish_reason {finish!r} != stop — the answer round did not complete")
open("$OUTDIR/deploy-check.ok", "w").write("ok")
print(f"deploy check ok: web_search called {len(searched)}x "
      f"({[e.get('status') for e in searched]}), reply {len(text)} chars "
      f"(temperature {temp_found}, citation {citation_found}), "
      f"finish {finish}, zero paid calls")
EOF

kill "$SRV" 2>/dev/null
wait "$SRV" 2>/dev/null || true
echo "deploy check complete; evidence $OUTDIR/deploy-check.json"