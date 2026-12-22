#!/bin/bash
# SPEC-63 Stage B measurement (paid-off window): serve Qwen4-35B-A3B-oQ4e-mtp from this worktree
# with the PAID search providers disabled, canary the setup, run the labelled-set harness against
# it, stop the server. One gpuq job per (arm, thinking mode). SPEC-63 is a two-arm A/B of the
# web_search description with NO server-side forcing in either arm (lead 12-19 rulings,
# rsi/SPEC-63.md Stage B; study rsi/STUDY-63.md):
#
#   bash scripts/research/s63_serve_measure.sh [port] [default|off] [S|R]
#
# arm S = the current sharp wording (feat/search-align: every forcing path deleted);
# arm R = the reference-style when-to-use wording (Open WebUI / AnythingLLM style). The wording
# is the only difference between the arms; the 139-row measurement clause decides what ships
# (ship R unless S beats it beyond the set's noise on recall in either mode with false-search
# not worse; a tie goes to the reference).
# The thinking-off job ALSO runs the no-forcing deploy check (the production check's exact
# shape, lead 12-18 ruling 2) on the same server before the harness: evidence in
# deploy-check-s63<ARM>.json (+ .ok only on PASS). A FAIL is recorded, not fatal — the 139-row
# data stands on its own; ruling 5 turns a FAIL into the measured third arm.
#
# Paid-off window: identical to s51_serve_measure.sh (READY-S51 §4-preflight): PROVIDER stays
# auto — the DISABLED filter only applies in auto mode (search.py:642) — and the six names match
# PAID (metasearch.py:246) name for name. The free tier at defaults is wikipedia + wttr_in +
# google_news. Outputs: rsi/s63/variant_s63<ARM>[-thinkoff].jsonl.
set -u
PORT="${1:-18994}"
case "$PORT" in
  *[!0-9]*) echo "port must be numeric (usage: $0 [port] [default|off])" >&2; exit 2 ;;
esac
THINKING="${2:-default}"
case "$THINKING" in
  default) SUFFIX="" ;;
  off) SUFFIX="-thinkoff" ;;
  *) echo "unknown thinking mode $THINKING (default|off)" >&2; exit 2 ;;
esac
ARM="${3:-S}"
case "$ARM" in
  S|R) ;;
  *) echo "unknown arm $ARM (S|R)" >&2; exit 2 ;;
esac
# 4th arg: first N rows only (step-0 smoke runs; 0 = the full 139)
LIMIT="${4:-0}"
case "$LIMIT" in
  *[!0-9]*) echo "limit must be numeric" >&2; exit 2 ;;
esac
VARIANT="s63${ARM}"
ROOT="$(pwd)"
# MS-152: research scripts name no machine paths — resolve them from paths.py, like the other
# research .sh scripts (grep "paths.py" scripts/research/*.sh).
eval "$(python3 "$ROOT/python/yunshu_verify/paths.py" --sh)"
MODEL="$YVP_MODELS_PRIMARY/mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
OUTDIR="$YVP_BUILD_ROOT/rsi/s63"
OUT="$OUTDIR/variant_${VARIANT}${SUFFIX}.jsonl"
SRV_LOG="$OUTDIR/serve_${VARIANT}${SUFFIX}.log"
PY="$ROOT/.venv/bin/python"
mkdir -p "$OUTDIR"
# every pass is FRESH by default: a result file from an earlier attempt (an aborted run) must
# never be resumed into a paid-off pass — move it aside as evidence. RESUME=1 resumes an
# identical-config paid-off partial (lead's resume rule: same commit, same server config, same
# row order, no paid providers — record the resume and both job ids in the READY file).
if [ "${RESUME:-0}" = "1" ]; then
  echo "RESUME=1: resuming the partial $OUT (lead resume rule)"
else
  for f in "$OUT" "$OUT.summary.json"; do
    [ -f "$f" ] && mv "$f" "$f.stale-$(date +%m%d-%H%M%S)"
  done
fi

EXTRA=(
  # the machine's ~/.yunshu key store switches auth on (a stored key enables it like a token), and
  # /v1/models is not a public path — job A-2's warm request died on a 401 there. The measurement
  # server is loopback-only and the harness sends no credentials: the dev opt-in turns auth off.
  YUNSHU_AUTH_DISABLED=true
  # the machine config points the APC disk dir at production's cache; the measurement server must
  # not write into it (env outranks the config file)
  YUNSHU_APC_DISK_DIR="$OUTDIR/apc"
  # PAID-OFF window: auto mode + the six paid providers disabled, name for name as PAID.
  YUNSHU_WEB_SEARCH_PROVIDER=auto
  YUNSHU_WEB_SEARCH_DISABLED=tavily,brave,exa,serper,perplexity,mojeek
  # never write the shared health snapshot in ~/.yunshu from a measurement server
  YUNSHU_WEB_SEARCH_HEALTH_FILE="$OUTDIR/websearch-health-${VARIANT}${SUFFIX}.json"
)

# the server must not inherit an auth token (the harness sends none); touch the log first so the
# readiness scan cannot race the server subshell's redirect (job A-2: "No such file or directory")
touch "$SRV_LOG"
mkdir -p "$OUTDIR/apc"
env -u YUNSHU_AUTH_TOKEN ${EXTRA[@]+"${EXTRA[@]}"} \
  "$PY" -m yunshu_cli serve --host 127.0.0.1 --port "$PORT" --no-console \
    --startup-timeout 900 --model "$MODEL" >"$SRV_LOG" 2>&1 &
SRV=$!
echo "server pid $SRV (arm $ARM, port $PORT), log $SRV_LOG"

# Readiness: the serve log is the source of truth ("Uvicorn running"), scanned with bash builtins
# — no process spawn per check. The first submission (job 1217-025516, 12-17) polled with a fresh
# python spawn every 5 s through a station under swap pressure (job_swap 36 GB) and never got a
# log line out, so gpuq's 10-min stall rule reaped it at 1000 s with the server already listening
# and 398 s of that window paused for production. The heartbeat below keeps the job log growing
# every 15 s regardless, and the loaded-model line carries the load's own timing.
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

# one real request through the chat route: the first request carries the route's lazy imports, and
# the warm-up keeps them off the measurement (the graceful_shutdown lesson, 12-17). It also
# records the served model id — the harness's --model must be the exact served id.
"$PY" - <<EOF || { echo "warm request failed"; tail -40 "$SRV_LOG"; kill "$SRV" 2>/dev/null; exit 1; }
import json, urllib.request
def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.load(r)
model = get("http://127.0.0.1:$PORT/v1/models")["data"][0]["id"]
open("$OUTDIR/model_id-$VARIANT$SUFFIX.txt", "w").write(model)
body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}],
                   "max_tokens": 1, "stream": False}).encode()
req = urllib.request.Request("http://127.0.0.1:$PORT/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    pass
EOF
echo "warm request ok"

# Canary (READY-S51 §4-preflight step 5), BEFORE the first measured request: the process env
# carries the DISABLED value, the live providers snapshot says auto + all six paid disabled with
# zero calls, one search message runs the free tier (wikipedia/wttr_in/google_news), and no paid
# provider took a call. Any violation aborts the job — a measurement never spends paid credits.
if ! ps eww "$SRV" | grep -q "YUNSHU_WEB_SEARCH_DISABLED=tavily,brave,exa,serper,perplexity,mojeek"; then
  echo "canary: the server env lacks the paid-off DISABLED value"
  tail -20 "$SRV_LOG"; kill "$SRV" 2>/dev/null; exit 1
fi
"$PY" - <<EOF || { echo "canary failed"; tail -40 "$SRV_LOG"; kill "$SRV" 2>/dev/null; exit 1; }
import json, urllib.request
BASE = "http://127.0.0.1:$PORT"
PAID = ("tavily", "brave", "exa", "serper", "perplexity", "mojeek")
FREE = ("wikipedia", "wttr_in", "google_news")

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return json.load(r)

def post(path, obj):
    req = urllib.request.Request(BASE + path, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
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
assert not bad, f"paid providers not disabled/zero before the canary: {bad}"

# The free tier HEAD-ON: the search message below depends on model behaviour (it may guess an
# open_page first — the 12-15 production pattern), so the provider test validates the free tier
# itself: at least one free provider must answer with rows (the preflight's "wikipedia/wttr/news
# rows in the result", without making the model's search trigger a setup requirement).
tested = []
for p in FREE:
    out = post("/v1/yunshu/search/test", {"provider": p, "query": "gold price today"})
    tested.append((p, out.get("ok"), len(out.get("rows") or []), out.get("error")))
assert any(t[1] for t in tested), f"no free provider returned rows: {tested}"

# End to end: one search message in the harness's exact chat shape — web_search_options is what
# makes the route OFFER the tool per request, and there is NO max_tokens: the first submission's
# 512-token cap cut the model's tool loop mid-flight (finish_reason=length at 50 tokens, five
# calls parsed, empty content). The message must answer 200 and leave structural evidence the
# path works (a reply, or search activity attributable to it), and NO paid provider may take a
# call; whether the model searched is a MEASURED variable, not a setup one.
model = open("$OUTDIR/model_id-$VARIANT$SUFFIX.txt").read().strip()
body = {"model": model,
        "messages": [{"role": "user", "content": "搜尋一下今日黃金價格（最新金價），簡短回答。"}],
        "web_search_options": {},
        "temperature": 0,
        "stream": False}
if "$THINKING" == "off":
    # the canary must verify the exact measured configuration, thinking included
    body["chat_template_kwargs"] = {"enable_thinking": False}
def free_requests(snap_):
    return {row["id"]: (row.get("health") or {}).get("requests") or 0
            for row in snap_["providers"] if row["id"] in FREE}

free_before = free_requests(get("/v1/yunshu/search/providers"))
req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    out = json.load(r)
text = ((out["choices"][0]["message"].get("content")) or "").strip()
# The reply may legitimately be empty: the model's tool loop can end on a tool-call message
# (observed on real corpus rows in every variant, and on prod_A's 7/139 too). What the canary
# must prove is that the path is STRUCTURALLY alive, so the evidence is: a reply, OR search
# activity attributable to this message (free-tier requests that grew since the snapshot above,
# or x_yunshu entries in the response). All three absent = a broken route = abort.
searched = (out.get("x_yunshu") or {}).get("web_search") or []
snap2 = get("/v1/yunshu/search/providers")
bad = paid_problems(snap2)
assert not bad, f"PAID CALL DETECTED after the canary search: {bad}"
free_after = free_requests(snap2)
grew = {p: free_after[p] - free_before[p] for p in FREE if free_after[p] > free_before.get(p, 0)}
assert text or searched or grew, (
    f"canary produced neither a reply nor any search activity (text={len(text)} chars, "
    f"x_yunshu entries={len(searched)}, free growth={grew})")
free_health = grew
open("$OUTDIR/canary-$VARIANT$SUFFIX.ok", "w").write("ok")
print(f"canary ok: mode auto, 6 paid disabled + zero calls, free rows {tested}, "
      f"reply {len(text)} chars, x_yunshu entries {len(searched)}, "
      f"free-tier growth after the message {free_health}")
EOF
echo "canary ok (arm $ARM)"

# The no-forcing deploy check (the production check's exact shape, lead 12-18 ruling 2) on this
# same server before the harness — thinking-off jobs only (the check's configuration). Evidence
# is written either way; a FAIL is RECORDED, not fatal (ruling 5: it turns into the measured
# third arm), and the 139-row run stands on its own.
if [ "$THINKING" = "off" ]; then
  DEPLOY_OUT="$OUTDIR/deploy-check-s63${ARM}.json"
  DEPLOY_OK="$OUTDIR/deploy-check-s63${ARM}.ok"
  for f in "$DEPLOY_OUT" "$DEPLOY_OK"; do
    [ -f "$f" ] && mv "$f" "$f.stale-$(date +%m%d-%H%M%S)"
  done
  "$PY" - <<PYEOF || echo "DEPLOY CHECK FAILED (recorded in $DEPLOY_OUT; the harness continues)"
import json, re, urllib.request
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

model = open("$OUTDIR/model_id-$VARIANT$SUFFIX.txt").read().strip()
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

# THE asserts (lead 12-18 ruling 2): web_search called AND a non-empty answer that uses the
# results — a temperature-like value for a Taipei weather query — with finish stop. SPEC-63: no
# forcing exists in this tree (the announce-retry guard and the keyword/fetch steers are
# deleted), so a PASS proves the model searches on its own.
TEMP_RE = re.compile(r"\d+\s*(?:°|度|\b[cF]\b|degre|cels|華氏)", re.IGNORECASE)
searched = (out.get("x_yunshu") or {}).get("web_search") or []
bad_after = paid_problems(get("/v1/yunshu/search/providers"))
assert not bad_after, f"PAID CALL DETECTED after the deploy check: {bad_after}"
text = ((out["choices"][0]["message"].get("content")) or "").strip()
finish = out["choices"][0].get("finish_reason")
temp_found = bool(TEMP_RE.search(text))
citation_found = bool(re.search(r"\[\d+\]", text))
evidence = {"arm": "$ARM", "model": model, "thinking": "off", "forcing": "none",
            "web_search_entries": searched,
            "finish_reason": finish, "content_chars": len(text),
            "temperature_found": temp_found, "citation_found": citation_found,
            "content_head": text[:400]}
open("$DEPLOY_OUT", "w").write(json.dumps(evidence, ensure_ascii=False, indent=1))
assert searched, (
    f"DEPLOY CHECK FAILED: no web_search call for 查詢今日台北天氣 with enable_thinking=false "
    f"(reply {len(text)} chars: {text[:120]!r})")
assert text, (
    "DEPLOY CHECK FAILED: empty answer — the tool loop must end on an answer round")
assert temp_found, (
    f"DEPLOY CHECK FAILED: the {len(text)}-char answer has no temperature-like value — it must "
    f"use the search results (head: {text[:120]!r})")
assert finish == "stop", (
    f"DEPLOY CHECK FAILED: finish_reason {finish!r} != stop — the answer round did not complete")
open("$DEPLOY_OK", "w").write("ok")
print(f"deploy check ok: web_search called {len(searched)}x "
      f"({[e.get('status') for e in searched]}), reply {len(text)} chars "
      f"(temperature {temp_found}, citation {citation_found}), "
      f"finish {finish}, zero paid calls")
PYEOF
fi

MODEL_ID=$(cat "$OUTDIR/model_id-$VARIANT$SUFFIX.txt")
if [ -z "$MODEL_ID" ]; then
  echo "the served model id is missing"; kill "$SRV" 2>/dev/null; exit 1
fi
set +e
"$PY" scripts/research/search_trigger_eval.py \
  --base "http://127.0.0.1:$PORT" \
  --model "$MODEL_ID" \
  --labelled scripts/research/data/websearch_trigger.jsonl \
  --variant "$VARIANT" --thinking "$THINKING" --out "$OUT" --limit "$LIMIT" --resume
RC=$?
set -e
kill "$SRV" 2>/dev/null
# the server dies by SIGTERM: `wait` returns its 143 status, and under `set -e` that would kill
# THIS script before the summary echo (both 12-18 thinkoff jobs and, likely, the morning A/B/C
# "failed" markers — the harness had already completed; the data was always valid)
wait "$SRV" 2>/dev/null || true
echo "harness rc=$RC; results $OUT (+ .summary.json)"
[ "$RC" = 0 ] && echo complete
exit "$RC"