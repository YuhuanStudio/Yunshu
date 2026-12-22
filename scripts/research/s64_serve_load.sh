#!/usr/bin/env bash
# SPEC-64 Stage B gate: the admission/release stalls under concurrent long-context load.
#
# Serves Qwen4-35B-A3B-oQ4e-mtp from the tree in CWD (the job's worktree: "before" = main
# b8ca5646d — admission evaluates the gathered vocab rows and republish zeroes the K/V tail;
# "after" = the branch tip — lazy admission, no zeroing) and runs the same deterministic load
# against it: 4 concurrent conversations, ~200K-token prompts (CJK+code agent-session shape),
# 2 turns each, temperature 0, spec decode on (the checkpoint's MTP head, YUNSHU_DRAFT unset).
#
# The gate harvests, from the serve log and the responses:
#   - "turn stages ... vocab=..." per turn — admission time; the gate is its p99 before/after
#   - "stall:" reports by class (set_context / _republish_reference / _republish_restore / other)
#   - "reference checkpoint stored" lines (the republish path actually ran)
#   - per-request output hashes — the two builds must produce identical tokens (class 1 changes
#     eval timing only; class 2 changes bytes nothing serialises)
#
# Outputs: rsi/s64/load-<ARM>.json, load-<ARM>.jsonl, serve-s64-<ARM>.log.
# SMOKE=1: one conversation, a short prompt — validates the script end to end, no gate numbers.
# No paid keys (web search disabled, provider auto); the APC disk dir is isolated from
# production's cache; the server never touches :8000.
set -uo pipefail

ARM="${1:?usage: s64_serve_load.sh before|after [port]  (SMOKE=1 for the short validation run)}"
PORT="${2:-18991}"
SMOKE="${SMOKE:-0}"
SERVE_ROOT="$(pwd)"
eval "$(python3 "$(git rev-parse --show-toplevel)/python/yunshu_verify/paths.py" --sh)"
MODEL=$YVP_MODELS_PRIMARY/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
OUTDIR=$YVP_BUILD_ROOT/rsi/s64
SRV_LOG="$OUTDIR/serve-s64-$ARM.log"
OUT="$OUTDIR/load-$ARM.json"
JSONL="$OUTDIR/load-$ARM.jsonl"
MODEL_ID_FILE="$OUTDIR/model_id-s64-$ARM.txt"
REV="$(git -C "$SERVE_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"

case "$ARM" in before|after) ;; *) echo "unknown arm $ARM" >&2; exit 2 ;; esac
mkdir -p "$OUTDIR"
[ -f "$OUT" ] && mv "$OUT" "$OUT.stale-$(date +%m%d-%H%M%S)"
[ -f "$JSONL" ] && mv "$JSONL" "$JSONL.stale-$(date +%m%d-%H%M%S)"
: > "$SRV_LOG"
# every run starts with an EMPTY APC dir: a previous SMOKE=1 run shares this dir and its
# 3-segment prompt is an exact prefix of conversation 0's full prompt — window 219's after arm
# restored that 768-token checkpoint for conv 0 turn 1 (serve log: "SSD hit, 768 tokens",
# first span 768:2048) while the before arm was cold, so the two arms saw different inputs on
# that one turn and its output hash differed. Cold-start both arms makes the identity gate
# symmetric (Flash-Next split prefill is not bit-invariant across chunkings — c11ac973a — so a
# checkpoint saved under a different prefill shape restores last-bit-different K/V).
rm -rf "$OUTDIR/apc-$ARM"
mkdir -p "$OUTDIR/apc-$ARM"

echo "arm=$ARM rev=$REV serve_root=$SERVE_ROOT port=$PORT smoke=$SMOKE"

env -u YUNSHU_AUTH_TOKEN \
  YUNSHU_AUTH_DISABLED=true \
  YUNSHU_APC_DISK_DIR="$OUTDIR/apc-$ARM" \
  YUNSHU_APC_MEMORY_GB=8 \
  YUNSHU_WEB_SEARCH_PROVIDER=auto \
  YUNSHU_WEB_SEARCH_DISABLED=tavily,brave,exa,serper,perplexity,mojeek \
  YUNSHU_WEB_SEARCH_HEALTH_FILE="$OUTDIR/websearch-health-s64-$ARM.json" \
  uv run --no-sync python -m yunshu_cli serve --host 127.0.0.1 --port "$PORT" --no-console \
    --startup-timeout 900 --model "$MODEL" >"$SRV_LOG" 2>&1 &
SRV=$!
trap 'kill "$SRV" 2>/dev/null' EXIT
echo "server pid $SRV, log $SRV_LOG"

# Readiness from the serve log (the s63 pattern: bash builtins, heartbeat every 15 s so the
# gpuq stall rule never sees a quiet job while the engine loads)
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
    case "$line" in *"Uvicorn running"*) running=1 ;; esac
  done < "$SRV_LOG"
  if [ "$running" = 1 ]; then ready=1; break; fi
  if [ $((SECONDS - hb)) -ge 15 ]; then
    hb=$SECONDS
    echo "still loading... ${SECONDS}s (server pid $SRV alive)"
  fi
  sleep 5
done
if [ "$ready" != 1 ]; then
  echo "server not ready in 25 min"
  exit 1
fi
echo "server listening on $PORT after ${SECONDS}s"

uv run --no-sync python - "$PORT" "$MODEL_ID_FILE" <<'EOF' || { echo "warm request failed"; tail -40 "$SRV_LOG"; exit 1; }
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
    model = json.load(r)["data"][0]["id"]
open(out, "w").write(model)
body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}],
                   "max_tokens": 8, "temperature": 0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    resp = json.load(r)
assert resp["choices"], resp
print("warm ok, model", model)
EOF

echo "running the load (smoke=$SMOKE)..."
uv run --no-sync python - "$PORT" "$MODEL_ID_FILE" "$JSONL" "$SMOKE" "$SRV_LOG" "$OUT" "$ARM" "$REV" <<'EOF'
import concurrent.futures, hashlib, json, re, sys, threading, time, urllib.request

port, model_id_file, jsonl_path, smoke, srv_log, out_path, arm, rev = sys.argv[1:9]
smoke = smoke == "1"
with open(model_id_file) as f:
    MODEL = f.read().strip()

# a deterministic CJK+code corpus, the shape of a long agent session
BASE = (
    "云起数推理引擎在 Apple Silicon 上以 MLX 栈运行，支持工具调用、JSON schema 约束解码与推测解码。"
    "The round driver batches concurrent rows: every request is a row that prefills on its own "
    "cache and joins a shared decode batch with slot buffers, per-row sampling and an APC prefix "
    "cache for every family whose cache components clone and restore exactly. "
    "def draft_vocab_probe(n_ids: int, high_frac: float) -> list[int]:\n"
    "    rows = []\n"
    "    for i in range(n_ids):\n"
    "        if i % 10 < int(high_frac * 10):\n"
    "            rows.append(65536 + (i * 7919) % 182784)\n"
    "        else:\n"
    "            rows.append(i % 65536)\n"
    "    return sorted(set(rows))\n"
    "生产环境的停顿报告记录了 mlx-global 线程在同一段栈上停留超过两秒的情况：APC SSD 恢复、"
    "draft_vocab.set_context 的 admission eval，以及 _republish_reference 的 K/V 清零。"
    "Measurement never spends paid API credits: the web search providers stay disabled and the "
    "harness records a paid-zero canary before and after every run.\n"
)

def make_text(i: int) -> str:
    # ~268 tokens per segment (tokenized locally, not estimated): 900 segments = 241K tokens,
    # K/V ≈ 4.6 GiB — above YUNSHU_APC_REFERENCE_MIN_GB's 4 GiB with margin, and inside the
    # production stall sizes (134K-600K), so the reference path runs
    segments = 3 if smoke else 900
    return "".join(f"[会话 {i} 段 {s}] " + BASE for s in range(segments))

FOLLOWUP = "请用三句话总结上面的内容，并指出其中提到的停顿类别。"

results: list[dict] = []
lock = threading.Lock()
done = [0]
t_start = time.perf_counter()

def chat(messages, max_tokens):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        resp = json.load(r)
    return resp, round((time.perf_counter() - t0) * 1000, 1)

def heartbeat():
    while time.perf_counter() - t_start < 3300:
        time.sleep(30)
        with lock:
            print(f"load heartbeat: {done[0]}/8 requests done, {int(time.perf_counter()-t_start)}s",
                  flush=True)

STAGGER = int(__import__("os").environ.get("S64_STAGGER", "45"))

def conversation(i: int):
    text = make_text(i)
    rec = {"conv": i, "turns": []}
    if i and not smoke:
        time.sleep(i * STAGGER)
        # staggered arrival: conversations 1..3 are admitted while conversation 0 (and then
        # each other) is mid-prefill — the production condition under which admission's eval
        # waited behind the stream (the stall signature). hit_stages keeps ONE record (the next
        # admission replaces it), so its lines are sparse under concurrency by design; the
        # stall blocks are the primary evidence, the turn-stage lines the supplement.
    messages = [{"role": "user", "content": text}]
    for turn in (1, 2):
        if turn == 2:
            messages = messages + [{"role": "assistant", "content": rec["turns"][0]["text"]},
                                   {"role": "user", "content": FOLLOWUP}]
        try:
            resp, ms = chat(messages, 256)
            usage = resp.get("usage", {})
            msg = resp["choices"][0]["message"]
            choice = resp["choices"][0]
            # the identity hash covers content AND reasoning_content (a thinking-mode reply can
            # spend its budget on reasoning before any content) plus the finish reason
            blob = json.dumps(
                {"content": msg.get("content"),
                 "reasoning_content": msg.get("reasoning_content")},
                ensure_ascii=False, sort_keys=True,
            )
            rec["turns"].append({
                "turn": turn, "ms": ms,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "finish_reason": choice.get("finish_reason"),
                "text_sha256": hashlib.sha256(blob.encode()).hexdigest(),
                "text": (msg.get("content") or "")[:200] if smoke else (msg.get("content") or "")[:200],
                "error": None,
            })
        except Exception as exc:  # fail closed: the record says so, the gate fails on it
            rec["turns"].append({"turn": turn, "ms": None, "error": repr(exc)})
        with lock:
            done[0] += 1
            print(f"conv {i} turn {turn} done: {rec['turns'][-1].get('prompt_tokens')} prompt tokens, "
                  f"{rec['turns'][-1].get('ms')} ms", flush=True)
    return rec

hb_thread = threading.Thread(target=heartbeat, daemon=True)
hb_thread.start()
n_convs = 1 if smoke else 4
with concurrent.futures.ThreadPoolExecutor(max_workers=n_convs) as pool:
    for rec in pool.map(conversation, range(n_convs)):
        results.append(rec)

with open(jsonl_path, "w") as f:
    for rec in results:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# the serve log: turn stages (admission time), stall reports by class, republish evidence
txt = open(srv_log, errors="replace").read()
pairs = re.findall(r"turn stages: ids=(\d+) hit=(\d+) \| standing=[\d.]+ vocab=([\d.]+) add=[\d.]+", txt)
vocab_ms = sorted(float(p[2]) for p in pairs)
ids = sorted(int(p[0]) for p in pairs)

def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]

stalls = txt.split("stall: thread")
classes = {"set_context": 0, "republish_reference": 0, "republish_restore": 0, "other": 0}
stall_lengths = []
for block in stalls[1:]:
    head = block.split("\n", 1)[0]
    m = re.search(r"on the same stack for ([\d.]+) s", head)
    if m:
        stall_lengths.append(float(m.group(1)))
    if "in set_context" in block:
        classes["set_context"] += 1
    elif "in _republish_reference" in block:
        classes["republish_reference"] += 1
    elif "in _republish_restore" in block:
        classes["republish_restore"] += 1
    else:
        classes["other"] += 1

summary = {
    "arm": "smoke" if smoke else arm,
    "rev": rev,
    "requests_done": done[0],
    "requests_failed": sum(1 for r in results for t in r["turns"] if t.get("error")),
    "turn_stages_n": len(vocab_ms),
    "vocab_ms": {
        "p50": pct(vocab_ms, 0.50), "p90": pct(vocab_ms, 0.90),
        "p99": pct(vocab_ms, 0.99), "max": vocab_ms[-1] if vocab_ms else None,
    },
    "prompt_ids": {"min": ids[0] if ids else None, "max": ids[-1] if ids else None},
    "stall_blocks": classes,
    "stall_lengths_s": {"min": min(stall_lengths) if stall_lengths else None,
                        "max": max(stall_lengths) if stall_lengths else None},
    "republish_stored_lines": len(re.findall(r"reference checkpoint stored", txt)),
    # comparable across builds: keyed by conversation and turn, sorted
    "outputs_sha256": sorted(
        f"{r['conv']}:{t['turn']}:{t['text_sha256']}"
        for r in results for t in r["turns"] if not t.get("error")
    ),
    "load_seconds": round(time.perf_counter() - t_start, 1),
}
json.dump(summary, open(out_path, "w"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
EOF
LOAD_RC=$?

if [ "$LOAD_RC" != 0 ]; then
  echo "load failed rc=$LOAD_RC"
  exit "$LOAD_RC"
fi
echo "load done; outputs: $JSONL $OUT"