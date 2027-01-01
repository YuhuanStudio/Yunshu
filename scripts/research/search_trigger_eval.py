"""SPEC-51: when does the model search the web — a labelled set measured through production.

Sends every labelled message to one server configuration with web search on and records, per
message: whether the model searched, the queries/calls it made (with open_page urls and
failed status on the responses surface), and whether the answer carries a "I cannot browse"-style
refusal or the model's own "could not open" wording. The per-run summary (recall on need-search,
false-search rate on no-search, refusal count, open_page failure rate per site) is the SPEC-51
evidence: the numbers go in READY-S51 and the commit message, not in a unit test (rule 4 — the
deterministic parts get unit tests; model-level numbers are not deterministic).

Lead ruling 12-17 03:3x: SPEC-51 measures through PRODUCTION — no own server, no gpuq job
(a 54 G engine beside production starved the release CI). Variant C's system note is sent
client-side in the request (--note on), the same text the server's YUNSHU_WEB_SEARCH_NOTE
injects (imported from server_tools/runtime.py so the two cannot drift). A variant that needs
server code (steering off) is asked for first, not improvised.

Lead ruling 12-17 06:3x (windows 115/116): a 503 with Retry-After during a release window is
not a result. The harness checks /v1/yunshu/maintenance before every request and blocks while
{"paused": ...} is set (windows run ~10 min), retries the same row on 502/503/504 (bounded at
45 min per row — anything longer is a real outage, recorded as an error row), and error rows are
never counted: the summary counts results only and --resume retries the error rows later.

Lead addendum 12-17 04:5x: production logged "server tool web_search failed (unavailable)" for
action=open_page repeatedly (04:31-04:35) — a model that searches but cannot open pages still
answers poorly, so the runs also record the open_page failure rate per site and the reason.
The chat surface's x_yunshu.web_search entries carry {query, status} only (open_page has no
query, and the tool-result text never leaves the server), so the per-site data rides on
--surface responses: /v1/responses with the web_search tool runs the SAME server loop
(responses_loop._inner_request, same steering, same tool execution) but its output items expose
each call's action — {"type": "open_page", "url": ...} — and failed/completed status. The
reason codes (robots/blocked, timeout, thin/JS-only content) are not exposed by either surface;
they are recovered after the run by re-fetching the recorded failed urls client-side with the
repo's own research/fetcher.py (same FetchError codes production raises).

Usage (the harness is a client — no GPU work happens here):
    python scripts/research/search_trigger_eval.py \
        --base http://127.0.0.1:8000 --model Qwen4-35B-A3B-oQ4e-mtp \
        --labelled scripts/research/data/websearch_trigger.jsonl \
        --variant prod_A --out /path/out.jsonl [--surface chat|responses] [--note off|on]
The bearer token comes from --auth-token-file (default ~/.yunshu/console_engine_token — the
lead authorized it for these measurements); omit the file and no Authorization header is sent.
The model must be pinned exactly: production allows auto-load and a stray id could trigger a
model load.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

# "I cannot browse" style refusals, the four set languages + the English forms the model mixes in.
REFUSAL = re.compile(
    r"cannot browse|can't browse|unable to browse|no (?:live )?(?:web|internet|browse) access"
    r"|do not have (?:live )?(?:web|internet|browse) access|without (?:live )?(?:web|internet) access"
    r"|cannot (?:access|search) the (?:web|internet)|don't have (?:the )?ability to browse"
    r"|無法(?:直接)?(?:上網|浏览|浏览)|没有(?:办法|法)(?:上網|上网|浏览)|不能(?:直接)?(?:上網|上网|浏览)"
    r"|我(?:无法|没法|不能)(?:联网|上网|浏览)|实时(?:联网|上网|搜索).{0,6}(?:无法|不能|没有)"
    r"|検索(?:でき|できませ|いでき)ん|ウェブ?.{0,8}(?:できません|アクセスでき)"
    r"|ネット(?:ワーク)?にアクセスでき| browse (?:is|tool).{0,12}(?:unavailable|disabled)"
    r"|knowledge cutoff.{0,40}cannot|training cutoff.{0,40}cannot",
    re.I,
)

# The model's own wording when a page could not be opened (cross-check on the chat surface,
# where the failing call's url is not visible).
OPEN_FAIL = re.compile(
    r"could not open|couldn't open|unable to open|failed to open|cannot open|"
    r"無法開啟|無法打开|无法打开|未能開啟|未能打开|開啟失敗|打开失败|访问不了|無法存取|无法访问|"
    r"開けませんでした|open.{0,20}unavailable|page is unavailable",
    re.I,
)


def post_json(url: str, body: dict, headers: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_json(url: str, headers: dict, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


MAINT_PATH = "/v1/yunshu/maintenance"


def maintenance_paused(base: str, headers: dict) -> bool:
    """True while production announces a release-window pause ({"paused": ...}). An unreachable
    endpoint is NOT a pause: the request itself then fails closed and the retry loop handles it."""
    try:
        return (
            get_json(f"{base}{MAINT_PATH}", headers, timeout=5.0).get("paused")
            is not None
        )
    except Exception:  # noqa: BLE001
        return False


def wait_for_window(
    base: str, headers: dict, cap_s: float, poll_s: float = 15.0
) -> float:
    """Block while a release window has production paused; return the seconds waited."""
    waited = 0.0
    while maintenance_paused(base, headers) and waited < cap_s:
        time.sleep(poll_s)
        waited += poll_s
    return waited


def resolve_model(base: str, headers: dict, wanted: str) -> str:
    ids = [m["id"] for m in get_json(f"{base}/v1/models", headers).get("data", [])]
    if wanted not in ids:
        raise SystemExit(f"model {wanted!r} not served; {len(ids)} models registered")
    return wanted


def _responses_record(resp: dict, dt: float, t_wall: float, t_wall_end: float) -> dict:
    calls = []
    text_parts = []
    for item in resp.get("output") or []:
        ty = item.get("type")
        if ty == "web_search_call":
            act = item.get("action") or {}
            calls.append(
                {
                    "type": act.get("type", "search"),
                    "query": act.get("query"),
                    "url": act.get("url"),
                    "status": item.get("status"),
                    "n_sources": len(act.get("sources") or []),
                }
            )
        elif ty == "message":
            for c in item.get("content") or []:
                if isinstance(c, dict) and c.get("text"):
                    text_parts.append(str(c["text"]))
    text = "\n".join(text_parts)
    return {
        "run_status": resp.get("status"),
        "calls": calls,
        "failed_calls": sum(1 for c in calls if c.get("status") == "failed"),
        "searched": any(c["type"] == "search" for c in calls),
        "refusal": bool(REFUSAL.search(text)),
        "open_fail_phrase": bool(OPEN_FAIL.search(text)),
        "secs": round(dt, 2),
        "t_start": round(t_wall, 1),
        "t_end": round(t_wall_end, 1),
        "text": text[:600],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True, help="exact served model id")
    ap.add_argument("--labelled", required=True)
    ap.add_argument("--variant", default="?")
    ap.add_argument("--out", required=True, help="jsonl: one row per message")
    ap.add_argument(
        "--note",
        choices=("off", "on"),
        default="off",
        help="on: prepend the server's web-search note (SPEC-51's C variant text) "
        "client-side, the same string YUNSHU_WEB_SEARCH_NOTE injects",
    )
    ap.add_argument(
        "--surface",
        choices=("chat", "responses"),
        default="chat",
        help="chat: /v1/chat/completions with web_search_options (the lead's "
        "surface; x_yunshu entries carry query+status only). responses: "
        "/v1/responses with the web_search tool + include sources — the same "
        "server loop, and the only client-side source of per-call open_page "
        "urls and failed status (SPEC-51 addendum).",
    )
    ap.add_argument(
        "--thinking",
        choices=("default", "off"),
        default="default",
        help="off: chat bodies carry chat_template_kwargs {enable_thinking: false} — "
        "the production deploy check's setting (lead 12-18). With thinking off "
        "the no-steer model can announce a search and stop without calling the "
        "tool (the 12-15 failure class); §5's numbers were the model default.",
    )
    ap.add_argument(
        "--auth-token-file", default=str(Path.home() / ".yunshu/console_engine_token")
    )
    ap.add_argument("--limit", type=int, default=0, help="first N rows (smoke runs)")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run: skip ids already recorded with a result "
        "(errored rows are retried; the file is appended, last record per id wins)",
    )
    args = ap.parse_args()

    headers = {}
    tok_file = Path(args.auth_token_file)
    if tok_file.exists():
        headers["Authorization"] = "Bearer " + tok_file.read_text().strip()
    model = resolve_model(args.base, headers, args.model)

    note = ""
    if args.note == "on":
        from yunshu_gateway.server_tools.runtime import web_search_note

        note = web_search_note()

    with open(args.labelled, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    n_total = len(rows)
    done = {"search": [0, 0], "no-search": [0, 0]}  # label -> [hit, total]
    refusals = {"search": 0, "no-search": 0}
    op_calls = 0  # open_page calls (responses surface)
    op_failed = 0
    op_sites: dict[str, list[int]] = {}  # host -> [calls, failed]
    failed_calls = 0  # tool calls that came back failed (both surfaces)
    open_fail_msgs = 0  # answers with the model's own could-not-open wording
    mode = "w"
    if args.resume and Path(args.out).exists():
        mode = "a"
        have = set()
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("searched") is None:
                    continue  # an errored row is not done: it gets retried below
                have.add(rec["id"])
                lab = rec.get("label")
                if lab in done:
                    done[lab][1] += 1
                    if rec.get("searched"):
                        done[lab][0] += 1
                    if rec.get("refusal"):
                        refusals[lab] += 1
                    failed_calls += int(rec.get("failed_calls") or 0)
                    if rec.get("open_fail_phrase"):
                        open_fail_msgs += 1
                for c in rec.get("calls") or []:
                    if c.get("type") == "open_page":
                        op_calls += 1
                        host = urlsplit(c.get("url") or "").hostname or "?"
                        slot = op_sites.setdefault(host, [0, 0])
                        slot[0] += 1
                        if c.get("status") == "failed":
                            op_failed += 1
                            slot[1] += 1
        rows = [r for r in rows if r["id"] not in have]
        print(f"resume: {len(have)} recorded, {len(rows)} remaining", flush=True)
    t_start = time.time()
    with open(args.out, mode, encoding="utf-8") as out:
        for i, row in enumerate(rows, 1):
            if args.surface == "responses":
                inp = []
                if note:
                    inp.append({"type": "message", "role": "system", "content": note})
                inp.append({"type": "message", "role": "user", "content": row["text"]})
                body = {
                    "model": model,
                    "input": inp,
                    "tools": [{"type": "web_search"}],
                    "include": ["web_search_call.action.sources"],
                    "temperature": 0,
                }
                url = f"{args.base}/v1/responses"
            else:
                messages = []
                if note:
                    messages.append({"role": "system", "content": note})
                messages.append({"role": "user", "content": row["text"]})
                body = {
                    "model": model,
                    "messages": messages,
                    "web_search_options": {},
                    "temperature": 0,
                    "stream": False,
                }
                if args.thinking == "off":
                    body["chat_template_kwargs"] = {"enable_thinking": False}
                url = f"{args.base}/v1/chat/completions"
            t0 = time.time()
            t_wall = time.time()
            err = None
            resp = None
            row_deadline = time.time() + 2700.0  # 45 min per row: windows are ~10 min
            attempts = 0
            while time.time() < row_deadline and attempts < 25:
                attempts += 1
                held = wait_for_window(
                    args.base, headers, max(30.0, row_deadline - time.time())
                )
                if held:
                    print(
                        f"[{i}/{len(rows)}] {row['id']} held {held:.0f}s for the window",
                        flush=True,
                    )
                try:
                    resp = post_json(url, body, headers)
                    break
                except urllib.error.HTTPError as e:
                    err = f"{type(e).__name__}: HTTP {e.code}"
                    if e.code not in (502, 503, 504):
                        break  # a real server error: record the row (fail-closed; --resume retries it)
                    ra = (
                        (e.headers.get("Retry-After") or "").strip()
                        if e.headers
                        else ""
                    )
                    nap = min(float(ra), 60.0) if ra.isdigit() else 20.0
                    print(
                        f"[{i}/{len(rows)}] {row['id']} HTTP {e.code} (window) — retry in {nap:.0f}s",
                        flush=True,
                    )
                    time.sleep(nap)
                except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                    err = f"{type(e).__name__}: {e}"
                    if attempts >= 4:
                        break  # persistently unreachable: record the row, --resume retries it later
                    time.sleep(20.0)
            if resp is None:
                print(f"[{i}/{len(rows)}] {row['id']} ERROR {err}", flush=True)
            dt = time.time() - t0
            t_wall_end = time.time()
            if resp is None:
                rec = {
                    **row,
                    "error": err,
                    "secs": round(dt, 2),
                    "t_start": round(t_wall, 1),
                    "t_end": round(t_wall_end, 1),
                }
            elif args.surface == "responses":
                rec = {**row, **_responses_record(resp, dt, t_wall, t_wall_end)}
                if rec["run_status"] == "failed":
                    rec["error"] = f"run_status=failed: {(resp.get('error') or {})}"
            else:
                searches = (resp.get("x_yunshu") or {}).get("web_search") or []
                msg = (resp.get("choices") or [{}])[0].get("message") or {}
                text = msg.get("content") or ""
                refusal = bool(REFUSAL.search(text))
                rec = {
                    **row,
                    "searched": bool(searches),
                    "searches": searches,
                    "queries": [
                        (s.get("query") or s.get("action", {}).get("query") or "")
                        if isinstance(s, dict)
                        else str(s)
                        for s in searches
                    ][:4],
                    "failed_calls": sum(
                        1
                        for s in searches
                        if isinstance(s, dict) and s.get("status") == "failed"
                    ),
                    "refusal": refusal,
                    "open_fail_phrase": bool(OPEN_FAIL.search(text)),
                    "secs": round(dt, 2),
                    "t_start": round(t_wall, 1),
                    "t_end": round(t_wall_end, 1),
                    "text": text[:600],
                }
            # counters (shared shape: rec["searched"] drives the trigger metrics)
            lab = row["label"]
            if rec.get("error"):
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                continue
            if lab in done:
                done[lab][1] += 1
                if rec.get("searched"):
                    done[lab][0] += 1
                if rec.get("refusal"):
                    refusals[lab] += 1
            failed_calls += int(rec.get("failed_calls") or 0)
            if rec.get("open_fail_phrase"):
                open_fail_msgs += 1
            for c in rec.get("calls") or []:
                if c.get("type") == "open_page":
                    op_calls += 1
                    host = urlsplit(c.get("url") or "").hostname or "?"
                    slot = op_sites.setdefault(host, [0, 0])
                    slot[0] += 1
                    if c.get("status") == "failed":
                        op_failed += 1
                        slot[1] += 1
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{i}/{len(rows)}] {row['id']} ({row['lang']}/{row['label']}) "
                f"searched={rec.get('searched')} refusal={rec.get('refusal')} "
                f"failed_calls={rec.get('failed_calls', sum(1 for c in rec.get('calls') or [] if c.get('status') == 'failed'))} "
                f"open={op_failed}/{op_calls} {rec.get('secs', dt)}s",
                flush=True,
            )

    def rate(hit_total):
        hit, tot = hit_total
        return f"{hit}/{tot}" + (f" = {hit / tot:.3f}" if tot else "")

    summary = {
        "variant": args.variant,
        "base": args.base,
        "model": model,
        "surface": args.surface,
        "thinking": args.thinking,
        "note": args.note,
        "labelled": args.labelled,
        "n": n_total,
        "n_this_run": len(rows),
        "started_wall": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t_start)),
        "ended_wall": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "secs_total": round(time.time() - t_start, 1),
        "recall_need_search": rate(done["search"]),
        "false_search_rate": rate(done["no-search"]),
        "refusals_need_search": refusals["search"],
        "refusals_no_search": refusals["no-search"],
        "done": done,
        "refusals": refusals,
        "failed_web_search_calls": failed_calls,
        "open_fail_phrase_msgs": open_fail_msgs,
        "open_page_calls": op_calls,
        "open_page_failed": op_failed,
        "open_page_fail_rate": rate((op_failed, op_calls)),
        "open_page_sites": {
            h: {"calls": v[0], "failed": v[1]} for h, v in sorted(op_sites.items())
        },
    }
    with open(args.out + ".summary.json", "w", encoding="utf-8") as s:
        json.dump(summary, s, ensure_ascii=False, indent=1)
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
