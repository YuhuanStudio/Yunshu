"""SPEC-65c probe: an SSD restore and a row-end store never freeze the rows already streaming.

One server (the tree the job runs from, port never :8000, a fresh APC scratch dir per run, a
small APC RAM tier so a ~192K-token checkpoint is handed off to the SSD tier -- the 65b probe
ran on a RAM hit and never exercised the SSD restore at all), then three cases:

  beside -- the spec's case: row B streams while a newcomer (A1 + a 500-token extra) arrives;
           its prefix hit restores from the SSD tier. Before/after the fix this must keep the
           stepped-restore engagement (a ticket begun beside the running row) and B's silence
           stays bounded.
  lone   -- the production defect SPEC-65c Q1 found in the logs: a big-hit newcomer arrives
           while the batch is EMPTY (production: a memory-held request released at the moment
           the last row finished). The admission gates refuse the ticket on "not running", so
           the whole chunked restore runs as one block on the MLX thread (4-14 s; one cold
           chunk eval up to 2780 ms). A second, small request (C) sent 1.5 s later measures
           what that block costs everyone else: before, C waits for the whole restore; after,
           C is admitted between restore units.
  store  -- the spec's row-end-store case: a COLD big row (C2, as big as the seed, a short
           reply) beside streaming B. A restored row cannot reference-capture (the
           restore_point gate), so its row end is cheap -- the production row-end stalls
           (7 of 8 in the 65b window, 2.1-2.3 s) are _republish_reference's eval at release,
           and that shape needs a cold row: its final checkpoint reference-captures during
           prefill and the eval runs at release. B's longest silence in C2's release window
           is the row-end store cost.

Recorded per case: B's inter-token gaps and longest silence inside the measured window, the
newcomers' TTFTs, every APC log line of the window, the stall_reporter entries attributable to
the window (classified from each entry's mlx-global_0 stack), the engagement-counter deltas from
/v1/yunshu/status, and which restore path the log shows (ticket vs plain). Fail-closed: the
restore cases must show their SSD hit ("APC lookup phases (SSD hit"), the store case must show
its reference capture (counter delta >= 1), and every case needs a non-empty reply and B
streaming inside the window.

    python s65c_restore_beside_decode.py --out DIR --cases beside,lone,store [--smoke]
        [--port 18991] [--apc-memory-gb 2] [--tokens-a 192000]

Outputs: DIR/s65c.json (summary), DIR/s65c.jsonl (one line per case), DIR/serve-s65c.log.
Run through gpuq; the server is killed on every exit. No paid keys (web search disabled).
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import contextlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import s65_span_beside_decode as s65  # noqa: E402  (corpus, tokenizer, stream/gap helpers)

MODEL_DIR = s65.MODEL_DIR
make_doc = s65.make_doc
n_ids = s65.n_ids
_tokenizer = s65._tokenizer
_post = s65._post
stream_chat = s65.stream_chat
gaps_in = s65.gaps_in

B_LEAD = 32
B_MAX_TOKENS = 1500
LONE_C_OLD_S = 1.5

WINDOW_KINDS = (
    ("stall", "stall: thread"),
    ("ticket", "APC restore ticket:"),
    ("ticket_done", "restore ticket done"),
    ("ticket_failed", "restore ticket failed"),
    ("disk_restore", "APC disk restore (chunked)"),
    ("disk_restore_plain", "APC disk restore:"),
    ("lookup", "APC lookup phases"),
    ("prefetch_check", "APC prefetch check:"),
    ("prefetch_none", "no SSD files"),
    ("prefetch_read", "APC prefetch:"),
    ("handoff_wait", "in-flight handoff"),
    ("admission", "Memory admission:"),
    ("turn_stages", "turn stages:"),
    ("apc_store", "APC store:"),
    ("apc_disk", "APC disk:"),
    ("write_behind", "write-behind: file written"),
    ("reference", "reference checkpoint"),
)

_TS_RE = re.compile(r"(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+")


def _wall(ts_str: str) -> float:
    return time.mktime(time.strptime(ts_str, "%Y-%m-%d %H:%M:%S"))


def window_log(log_text: str, t_from: float, t_to: float) -> list[dict]:
    out = []
    for line in log_text.splitlines():
        m = _TS_RE.match(line)
        if not m:
            continue
        try:
            ts = _wall(m["ts"])
        except ValueError:
            continue
        if not (t_from - 2 <= ts <= t_to + 2):
            continue
        kind = next((k for k, needle in WINDOW_KINDS if needle in line), None)
        if kind is None:
            continue
        out.append(
            {
                "t": round(ts - t_from, 3),
                "kind": kind,
                "text": line.split(" INFO ", 1)[-1].split(" WARNING ", 1)[-1][:200],
            }
        )
    return out


_STALL_RE = re.compile(
    r"(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ WARNING yunshu_engine\.stall_reporter: "
    r"stall: thread mlx-global_0 on the same stack for (?P<dur>[\d.]+) s"
)


def classify_stalls(log_text: str) -> list[dict]:
    """Every stall entry with its mlx-global_0 classification (the stack sections below the
    header line belong to the entry until the next header)."""
    entries: list[dict] = []
    cur: dict | None = None
    section: str | None = None
    for line in log_text.splitlines():
        m = _STALL_RE.match(line)
        if m:
            if cur:
                entries.append(cur)
            cur = {
                "ts": _wall(m["ts"]),
                "dur_s": float(m["dur"]),
                "global_0": [],
            }
            section = None
            continue
        if cur is None:
            continue
        if line.startswith("--- "):
            section = line.strip() == "--- mlx-global_0"
            continue
        if section:
            cur["global_0"].append(line)
    if cur:
        entries.append(cur)
    for e in entries:
        s = "\n".join(e.pop("global_0"))
        e["kind"] = (
            "chunked_restore"
            if "_chunked_arrays" in s
            else "republish_reference"
            if "_republish_reference" in s
            else "snapshot_row"
            if "snapshot_prompt_cache_row" in s
            else "handoff_wait"
            if "wait_handoffs" in s or "handoff" in s
            else "queue_join"
            if "queue.join" in s or "_q.join" in s
            else "other"
        )
    return entries


def status_counters(port: int) -> dict:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/v1/yunshu/status", timeout=15
        ) as r:
            return json.load(r).get("optimizations", {})
    except Exception:  # noqa: BLE001 — a missing snapshot is recorded, never fatal
        return {}


def counter_delta(before: dict, after: dict) -> dict:
    out = {}
    for k in sorted(set(before) | set(after)):
        d = after.get(k, {}).get("count", 0) - before.get(k, {}).get("count", 0)
        if d:
            out[k] = d
    return {
        k: v for k, v in out.items() if "apc" in k or "restore" in k or "prefetch" in k
    }


def wait_for_ssd_landing(
    log_path: Path, min_tokens: int, timeout: float, what: str, since_line: int = 0
) -> int | None:
    """Wait until the serve log shows a checkpoint of at least ``min_tokens`` tokens whose
    SSD file has actually landed -- a lookup can hit it. Two forms land one: the async
    write-behind worker ("file written") and the synchronous inline write of a checkpoint too
    big for the RAM tier ("APC store: N tokens ok=True in X ms" -- attempt 1's 190464-token
    seed store took this form and cost 3200 ms; the wait matched only the async form, so it
    timed out on a checkpoint that had landed). The inline form counts only at X >= 500 ms:
    SPEC-65c Q2 made over-budget captures take the owned handoff, whose own "ok=True" line
    fires at QUEUE time (~15 ms -- the after run's first attempt matched it early, the file
    was still on the writer, and the newcomer's lookup fell back to the RAM tier). 100K
    tokens is >= 1.9 GiB, ~1 s at SSD speed, so a real inline write never takes < 500 ms.
    ``since_line``: only lines after that index count (an earlier case's landing must not
    satisfy this one's wait)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        text = log_path.read_text(errors="replace") if log_path.exists() else ""
        tail = "\n".join(text.splitlines()[since_line:])
        for m in re.finditer(
            r"write-behind: file written \(ok=True\) in \d+ ms, (\d+) tokens"
            r"|APC store: (\d+) tokens ok=True in (\d+(?:\.\d+)?) ms",
            tail,
        ):
            if m.group(1) is not None:
                tokens = int(m.group(1))
            elif float(m.group(3)) < 500.0:
                continue  # the handoff's queue-time line: the file lands seconds later
            else:
                tokens = int(m.group(2))
            if tokens >= min_tokens:
                return tokens
        time.sleep(2)
    print(
        f"  no SSD landing for {what} (>= {min_tokens} tokens) in {timeout:.0f}s",
        flush=True,
    )
    return None


def _stream_thread(port, model, text, max_tokens, stamps, state):
    def run():
        try:
            _, tx, us = stream_chat(
                port,
                model,
                [{"role": "user", "content": text}],
                max_tokens,
                stamps_out=stamps,
            )
            state.update(text=tx, usage=us)
        except Exception as exc:  # noqa: BLE001
            state["error"] = repr(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def run_beside(
    case: str, port: int, model: str, scale: dict, srv_log: Path, seed_n: int
) -> dict | None:
    """Row B streams; the newcomer (seed doc + extra) arrives after B's lead. The spec's case."""
    a_text = seed_n["text"]
    extra, extra_n = make_doc(_tokenizer_cache(), "s65c-a2x", scale["a2_extra"])
    newcomer_text = a_text + "\n" + extra
    newcomer_ids = n_ids(_tokenizer_cache(), newcomer_text)
    print(f"case {case}: newcomer local {newcomer_ids} (+{extra_n})", flush=True)

    b_stamps: list = []
    b_state: dict = {}
    b_thread = _stream_thread(
        port, model, s65.B_PROMPT, scale["b_max_tokens"], b_stamps, b_state
    )
    if not _wait_lead(b_stamps, b_thread, b_state, case, scale["lead"]):
        return None
    t_send_wall = time.time()
    t_send_mono = time.perf_counter()
    counters_before = status_counters(port)
    stamps, text, usage = stream_chat(
        port,
        model,
        [{"role": "user", "content": newcomer_text}],
        scale["a2_max_tokens"],
    )
    counters_after = status_counters(port)
    if not stamps:
        print(f"case {case}: newcomer streamed no tokens", flush=True)
        return None
    ttft_ms = round((stamps[0][1] - t_send_mono) * 1000, 1)
    in_window = [s for (_, s) in b_stamps if t_send_mono <= s <= stamps[0][1]]
    if len(in_window) < 2:
        print(
            f"case {case}: B had only {len(in_window)} token(s) inside the window -- fail closed",
            flush=True,
        )
        return None
    b_thread.join(timeout=900)
    if not b_state.get("text"):
        print(
            f"case {case}: B's reply is empty (error={b_state.get('error')}) -- fail closed",
            flush=True,
        )
        return None
    t_done_wall = time.time()
    return _finish_case(
        case,
        port,
        model,
        srv_log,
        t_send_wall,
        t_done_wall,
        stamps,
        usage,
        ttft_ms,
        newcomer_ids,
        b_stamps,
        in_window,
        counters_before,
        counters_after,
        window=[t_send_wall, stamps[0][0]],
        mono_window=(t_send_mono, stamps[0][1]),
    )


def run_lone(
    case: str, port: int, model: str, scale: dict, srv_log: Path, seed_n: int
) -> dict | None:
    """The production defect: a big-hit newcomer arrives while the batch is EMPTY; a small cold
    request C sent 1.5 s later measures what the whole-block restore costs everyone else."""
    a_text = seed_n["text"]
    extra, extra_n = make_doc(_tokenizer_cache(), "s65c-a3x", scale["lone_extra"])
    a3_text = a_text + "\n" + extra
    a3_ids = n_ids(_tokenizer_cache(), a3_text)
    c_text, c_ids = make_doc(_tokenizer_cache(), "s65c-c", scale["cold_c"])
    print(f"case {case}: A3 local {a3_ids} (+{extra_n}), C local {c_ids}", flush=True)

    # the batch must be empty: nothing else may be running (the previous case joined its rows)
    time.sleep(2.0)
    t_send_wall = time.time()
    t_send_mono = time.perf_counter()
    counters_before = status_counters(port)
    a3_stamps: list = []
    a3_state: dict = {}
    a3_thread = _stream_thread(
        port, model, a3_text, scale["a3_max_tokens"], a3_stamps, a3_state
    )
    time.sleep(LONE_C_OLD_S)
    c_send_mono = time.perf_counter()
    c_stamps: list = []
    c_state: dict = {}
    c_thread = _stream_thread(
        port, model, c_text, scale["c_max_tokens"], c_stamps, c_state
    )
    a3_thread.join(timeout=1800)
    if not a3_state.get("text"):
        print(
            f"case {case}: A3's reply is empty (error={a3_state.get('error')}) -- fail closed",
            flush=True,
        )
        return None
    c_thread.join(timeout=600)
    if not c_state.get("text"):
        print(
            f"case {case}: C's reply is empty (error={c_state.get('error')}) -- fail closed",
            flush=True,
        )
        return None
    counters_after = status_counters(port)
    if not a3_stamps:
        print(f"case {case}: A3 streamed no tokens", flush=True)
        return None
    a3_ttft_ms = round((a3_stamps[0][1] - t_send_mono) * 1000, 1)
    c_ttft_ms = round((c_stamps[0][1] - c_send_mono) * 1000, 1)
    t_done_wall = time.time()
    rec = _finish_case(
        case,
        port,
        model,
        srv_log,
        t_send_wall,
        t_done_wall,
        a3_stamps,
        a3_state.get("usage"),
        a3_ttft_ms,
        a3_ids,
        [],
        [],
        counters_before,
        counters_after,
        window=[t_send_wall, a3_stamps[0][0]],
        mono_window=(t_send_mono, a3_stamps[0][1]),
    )
    rec["c_ttft_ms"] = c_ttft_ms
    rec["c_tokens"] = len(c_stamps)
    rec["a3_send_to_c_send_s"] = LONE_C_OLD_S
    return rec


_tok_cache: list = []


def _tokenizer_cache():
    if not _tok_cache:
        _tok_cache.append(_tokenizer())
    return _tok_cache[0]


def _wait_lead(b_stamps, b_thread, b_state, case, lead) -> bool:
    deadline = time.time() + 600
    while len(b_stamps) < lead:
        if time.time() > deadline or (not b_thread.is_alive() and not b_stamps):
            print(
                f"case {case}: B never reached the lead tokens ({len(b_stamps)} < {lead}), error={b_state.get('error')}",
                flush=True,
            )
            return False
        time.sleep(0.2)
    return True


# Work windows of the store/flush/release paths, derived from the serve log's duration lines:
# each line completes at its timestamp, so the work ran [ts - duration, ts]. Q2's gate metric
# (lead 12-20 16:3x: B silence <=200 ms in the store case) is the largest B gap overlapping one
# of these windows -- the raw lifecycle max also carries the normal span-interleaving cadence
# (before10: p99 180.4 ms, a ~450-gap 100-450 ms tail totalling 81.3 s), which is 65b's
# scheduling, not a store. rsi/s65c/q2-design.md.
_STORE_EVENT_PATTERNS = (
    (
        re.compile(
            r"APC checkpoint store at (\d+) tokens: (\d+) ms on the driver thread"
        ),
        "interval_store",
    ),
    (re.compile(r"APC store: (\d+) tokens ok=\w+ in ([\d.]+) ms"), "apc_store"),
    (
        re.compile(r"APC disk: (\d+)-token checkpoint .*written in (\d+) ms"),
        "disk_write",
    ),
    (re.compile(r"deferred checkpoints flushed in ([\d.]+) ms"), "deferred_flush"),
    (re.compile(r"APC store phases \((\d+) tokens\): total (\d+) ms"), "store_phases"),
)


def store_event_windows(log_text: str) -> list[tuple[float, float, str]]:
    """(start_wall, end_wall, label) of every store/flush work window the serve log reports."""
    out: list[tuple[float, float, str]] = []
    for line in log_text.splitlines():
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3})", line)
        if not m:
            continue
        for pat, label in _STORE_EVENT_PATTERNS:
            mm = pat.search(line)
            if not mm:
                continue
            ts = (
                datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
                + int(m.group(2)) / 1000.0
            )
            dur = float(mm.groups()[-1]) / 1000.0
            n_tokens = mm.groups()[0] if len(mm.groups()) > 1 else ""
            out.append((ts - dur, ts, f"{label}:{n_tokens}"))
            break
    return out


def run_store(
    case: str, port: int, model: str, scale: dict, srv_log: Path, seed_n: int
) -> dict | None:
    """Q2's shape -- a COLD big row beside streaming B.

    A restored row cannot reference-capture (the restore_point gate in _reference_capture), so
    its row end is cheap: the decode-tail store defers by design and its final checkpoint drops
    as reference-unavailable (before3/4/5's A4: "no reference snapshot and no room for a copy").
    The production row-end stalls (7 of 8 in the 65b window, 2.1-2.3 s each) are
    _republish_reference's eval at release -- and that shape needs a cold row: its final
    checkpoint reference-captures during prefill (lazy), and the eval runs when the row
    releases, beside B. B's longest silence in C2's release window is the row-end store cost;
    the reference-capture counter proves the shape engaged. The deferred decode-tail store's
    own cost is read from the serve log (the "decode cache stored ... store X ms" lines run
    beside B when a newer reply or the follow-up triggers the flush)."""
    del seed_n  # C2 is cold by design: it shares no prefix with the seed entry
    c_text, c_n = make_doc(_tokenizer_cache(), "s65c-c2", scale["c2_tokens"])
    print(f"case {case}: C2 cold local {c_n}", flush=True)

    b_stamps: list = []
    b_state: dict = {}
    b_thread = _stream_thread(
        port, model, s65.B_PROMPT, scale["b_max_store_tokens"], b_stamps, b_state
    )
    if not _wait_lead(b_stamps, b_thread, b_state, case, scale["lead"]):
        return None
    t_send_wall = time.time()
    c_send_mono = time.perf_counter()
    counters_before = status_counters(port)
    c_stamps: list = []
    c_state: dict = {}
    c_thread = _stream_thread(
        port, model, c_text, scale["c2_max_tokens"], c_stamps, c_state
    )
    c_thread.join(timeout=1800)
    # gpuq SIGSTOPs the whole tree the moment foreground traffic appears on production, and
    # the wall clock keeps running against the join deadline. A mid-prefill pause (before9:
    # paused at 39% of C2's prefill, 45+ min) would expire the deadline while C2's stream
    # is still alive -- re-join in slices within a total case budget instead of failing the
    # case on a pause. A genuinely dead/stuck stream still fails closed below.
    while (
        not c_state.get("text")
        and c_thread.is_alive()
        and time.perf_counter() - c_send_mono < 5400.0
    ):
        c_thread.join(timeout=120)
    if not c_state.get("text"):
        print(
            f"case {case}: C2's reply is empty (error={c_state.get('error')}) -- fail closed",
            flush=True,
        )
        return None
    t_c2_end_mono = time.perf_counter()
    t_c2_end = time.time()
    # the release eval can outlast the stream close: let the window and the log settle
    time.sleep(3.0)
    counters_after = status_counters(port)
    # B is sized to still be streaming at C2's release (b_max_store_tokens). Do NOT wait
    # for B's full stream: the release window closed at t_c2_end + 3.0 s, so the stamps
    # collected so far are final for it, and _stream_thread only sets state["text"] when
    # the stream COMPLETES -- a lingering B (the normal case) would trip an empty-text
    # fail-closed. A short join reaps B only if it happened to finish; the daemon thread
    # and the server teardown end the rest. Store must be the last case (default order):
    # a lingering B would decode beside any later case's rows.
    b_thread.join(timeout=10.0)
    if b_thread.is_alive():
        print(
            f"case {case}: B still streaming after C2's release window (by design); "
            "server teardown ends it",
            flush=True,
        )
    elif not b_state.get("text"):
        print(f"case {case}: B's reply is empty -- fail closed", flush=True)
        return None
    rec = _finish_case(
        case,
        port,
        model,
        srv_log,
        t_send_wall,
        t_c2_end,
        c_stamps,
        c_state.get("usage"),
        round((c_stamps[0][1] - c_send_mono) * 1000, 1),
        c_n,
        b_stamps,
        [s for (_, s) in b_stamps if c_send_mono <= s <= t_c2_end_mono],
        counters_before,
        counters_after,
        window=[t_send_wall, t_c2_end],
        mono_window=(c_send_mono, t_c2_end_mono),
        require_hit=False,  # C2 is cold by design: the shape is the capture, not the hit
    )
    if rec is None:
        return None
    ref_delta = rec["counter_delta"].get("apc_reference_capture", 0)
    if ref_delta < 1:
        print(
            f"case {case}: no reference capture (delta {ref_delta}) -- the republish shape "
            "did not engage -- fail closed",
            flush=True,
        )
        return None
    # B must still be streaming through C2's release window (last token -> stream end + margin)
    rel_from_mono = c_stamps[-1][1] if c_stamps else c_send_mono
    rel_to_mono = t_c2_end_mono + 3.0
    b_in_release = [s for (_, s) in b_stamps if rel_from_mono <= s <= rel_to_mono]
    if len(b_in_release) < 2:
        print(
            f"case {case}: B had only {len(b_in_release)} token(s) inside C2's release window -- fail closed",
            flush=True,
        )
        return None
    pairs = list(zip(b_stamps, b_stamps[1:], strict=False))
    silences = [
        min(b, rel_to_mono) - max(a, rel_from_mono)
        for (_, a), (_, b) in pairs
        if min(b, rel_to_mono) > max(a, rel_from_mono)
    ]
    rec["b_release_silence_ms"] = round(max(silences) * 1000, 1) if silences else 0.0
    rec["release_window_s"] = round(rel_to_mono - rel_from_mono, 3)
    rec["reference_captured"] = ref_delta
    # Q2's gate metric: the largest B gap caused by a store/flush/release work window (the
    # serve log's duration lines). The raw lifecycle max also carries the normal span
    # cadence, so the top-10 gaps ship with their wall times and the events overlapping
    # them, for causation.
    log_text = srv_log.read_text(errors="replace") if srv_log.exists() else ""
    windows = store_event_windows(log_text)
    wall_pairs = [(a[0], b[0]) for a, b in zip(b_stamps, b_stamps[1:], strict=False)]
    gaps = sorted((b - a, a, b) for (a, b) in wall_pairs)
    rec["b_top_gaps"] = [
        {
            "gap_ms": round(g * 1000, 1),
            "wall_start": round(a, 3),
            "wall_end": round(b, 3),
            "events": [lbl for (ws, we, lbl) in windows if ws <= b and a <= we],
        }
        for (g, a, b) in gaps[-10:][::-1]
    ]
    caused = [
        g for (g, a, b) in gaps if any(ws <= b and a <= we for (ws, we, _) in windows)
    ]
    rec["b_store_silence_ms"] = round(max(caused) * 1000, 1) if caused else 0.0
    rec["b_store_silence_gaps"] = len(caused)
    if rec["b_store_silence_ms"] > 200.0:
        print(
            f"case {case}: GATE FAIL -- store-caused B silence "
            f"{rec['b_store_silence_ms']} ms > 200 ms (lead 12-20 16:3x)",
            flush=True,
        )
    return rec


def _finish_case(
    case,
    port,
    model,
    srv_log,
    t_send_wall,
    t_done_wall,
    stamps,
    usage,
    ttft_ms,
    ids,
    b_stamps,
    b_in_window,
    counters_before,
    counters_after,
    window,
    mono_window,
    require_hit: bool = True,
) -> dict | None:
    log_text = srv_log.read_text(errors="replace") if srv_log.exists() else ""
    wlog = window_log(log_text, window[0], window[1])
    cached = (usage or {}).get("prompt_tokens_details", {}).get("cached_tokens")
    hit = s65.parse_hit(log_text, ids, t_send_wall)
    ssd_hit = any(e["kind"] == "lookup" and "SSD hit" in e["text"] for e in wlog)
    ticket = any(e["kind"] == "ticket" for e in wlog)
    ticket_done = any(e["kind"] == "ticket_done" for e in wlog)
    plain_chunked = any(e["kind"] == "disk_restore" for e in wlog) and not ticket_done
    stalls = [
        e
        for e in classify_stalls(log_text)
        if window[0] - 2 <= e["ts"] <= t_done_wall + 2
    ]
    engaged = bool((cached or 0) > 0 or (hit or 0) > 0)
    # require_hit=False: the store case's cold row engages through the reference capture, not
    # through a hit -- its own validation is the capture counter (run_store).
    if require_hit and not engaged:
        print(
            f"case {case}: no cache engagement (cached={cached}, hit={hit}) -- fail closed",
            flush=True,
        )
        return None
    if require_hit and not ssd_hit:
        print(
            f"case {case}: no 'APC lookup phases (SSD hit' line in the window (cached={cached}, "
            f"hit={hit}) -- the RAM tier served the hit; the SSD-restore case is void -- fail closed",
            flush=True,
        )
        return None
    spans = s65.parse_spans(log_text, ids, t_send_wall, t_done_wall + 5)
    return {
        "case": case,
        "prompt_tokens_local": ids,
        "prompt_tokens_server": (usage or {}).get("prompt_tokens"),
        "ttft_ms": ttft_ms,
        "cached_tokens": cached,
        "hit_tokens": hit,
        "ssd_hit": ssd_hit,
        "restore_path": "ticket"
        if ticket_done
        else ("plain" if plain_chunked else ("ticket_begun" if ticket else "none")),
        "ticket_begun": ticket,
        "ticket_done": ticket_done,
        "stalls_in_window": len(stalls),
        "stall_kinds": {
            k: sum(1 for e in stalls if e["kind"] == k)
            for k in {e["kind"] for e in stalls}
        },
        "stall_max_s": max((e["dur_s"] for e in stalls), default=0.0),
        "counter_delta": counter_delta(counters_before, counters_after),
        "window_log": wlog,
        "n_spans": len(spans),
        "case_seconds": round(t_done_wall - t_send_wall, 1),
        "b_tokens_in_window": len(b_in_window),
        **(
            {"b_gaps": gaps_in(b_stamps, mono_window[0], mono_window[1])}
            if b_stamps
            else {}
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="beside,lone,store")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--apc-memory-gb", type=float, default=2.0)
    ap.add_argument("--tokens-a", type=int, default=192_000)
    ap.add_argument("--startup-timeout", type=int, default=900)
    args = ap.parse_args()

    scale = {
        "a2_extra": 500,
        "lone_extra": 300,
        "cold_c": 8_000,
        "lead": B_LEAD,
        "b_max_tokens": B_MAX_TOKENS,
        "a2_max_tokens": 64,
        "a3_max_tokens": 8,
        "c_max_tokens": 8,
        # the store case's cold row: Qwen4's full-attention K/V is 20 KiB/token (10 full
        # layers x 2 kv heads x 256 head_dim x K+V x bf16 -- KV quant is a lossy option,
        # off by default), so 250K tokens = 4.77 GiB, over the 4.0 GiB reference minimum
        # that the seed's 192K (3.58 GiB) is not -- before6's C2 at seed size dropped its
        # final checkpoint ("no reference snapshot and no room for a copy") instead of
        # capturing it. A short reply: the shape is the release eval, not the reply.
        "c2_tokens": 250_000,
        "c2_max_tokens": 8,
        # the store case's B must still be streaming when C2 releases (C2's lifecycle is
        # ~80 s: before7 admitted at 14:00:25.7, reference stored 14:01:44.7; before8
        # 14:27:01.5 -> 14:28:21.7). B's rate under C2's prefill contention is NOT stable:
        # 50 tok/s in before7 (1500 tokens in 30 s), 125 tok/s in before8 (6000 in 48 s) --
        # MTP verify acceptance varies run to run, so no fixed size is safe at the slow end.
        # 20000 tokens cover every observed rate with >=2x margin (125 tok/s -> 160 s vs the
        # 80.7 s B must survive) and run_store does NOT wait for B's full stream: the release
        # window is closed by then, so the stamps collected so far are final for it and the
        # daemon thread + server teardown end the rest. The beside case keeps B_MAX_TOKENS.
        "b_max_store_tokens": 20_000,
    }
    if args.smoke:
        scale = {
            "a2_extra": 200,
            "lone_extra": 150,
            "cold_c": 4_000,
            "lead": 8,
            "b_max_tokens": 300,
            "a2_max_tokens": 16,
            "a3_max_tokens": 4,
            "c_max_tokens": 4,
            "c2_tokens": 8_000,
            "c2_max_tokens": 4,
            "b_max_store_tokens": 3000,
        }
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    apc_dir = outdir / "apc-s65c"
    if apc_dir.exists():
        shutil.rmtree(apc_dir)
    apc_dir.mkdir(parents=True)
    srv_log = outdir / "serve-s65c.log"

    print(
        f"probe cases={cases} smoke={args.smoke} port={args.port} "
        f"apc_memory_gb={args.apc_memory_gb} tokens_a={args.tokens_a}",
        flush=True,
    )
    print(
        f"git head: {subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}",
        flush=True,
    )
    tok = _tokenizer_cache()

    env = dict(_hermetic.scrub()[0])
    env.pop("YUNSHU_AUTH_TOKEN", None)
    env.update(
        {
            "YUNSHU_AUTH_DISABLED": "true",
            "YUNSHU_APC_DISK_DIR": str(apc_dir),
            "YUNSHU_APC_MEMORY_GB": str(args.apc_memory_gb),
            "YUNSHU_WEB_SEARCH_PROVIDER": "auto",
            "YUNSHU_WEB_SEARCH_DISABLED": "tavily,brave,exa,serper,perplexity,mojeek",
        }
    )
    if args.smoke:
        # smoke verifies the script's mechanics: the 4 GiB default reference minimum would
        # void the store case's small cold row (its K/V is far below it)
        env["YUNSHU_APC_REFERENCE_MIN_GB"] = "0.0001"
    root = str(Path(__file__).resolve().parents[2])
    with srv_log.open("w") as lf:
        srv = subprocess.Popen(  # noqa: S603
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "-m",
                "yunshu_cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
                "--no-console",
                "--startup-timeout",
                str(args.startup_timeout),
                "--model",
                MODEL_DIR,
            ],
            env=_hermetic.server_env(declared=env),
            stdout=lf,
            stderr=subprocess.STDOUT,
            cwd=root,
        )

        def fail(msg: str) -> int:
            print(f"FAIL: {msg}", flush=True)
            with contextlib.suppress(OSError):
                print(srv_log.read_text(errors="replace")[-3000:], flush=True)
            return 1

        try:
            ready, t0, hb = False, time.time(), 0.0
            while time.time() - t0 < args.startup_timeout:
                if srv.poll() is not None:
                    return fail("server died during startup")
                if srv_log.exists() and "Uvicorn running" in srv_log.read_text(
                    errors="replace"
                ):
                    ready = True
                    break
                if time.time() - hb >= 15:
                    hb = time.time()
                    print(
                        f"still loading... {int(time.time() - t0)}s (server alive)",
                        flush=True,
                    )
                time.sleep(5)
            if not ready:
                return fail(f"server not ready in {args.startup_timeout}s")
            print(f"server up after {int(time.time() - t0)}s", flush=True)
            with urllib.request.urlopen(
                f"http://127.0.0.1:{args.port}/v1/models", timeout=10
            ) as r:
                model = json.load(r)["data"][0]["id"]

            # seed: A1 (the document whose checkpoint must land on the SSD tier)
            print(f"seeding A1 ({args.tokens_a} tokens)...", flush=True)
            a_text, a_n = make_doc(tok, "s65c-a", args.tokens_a)
            print(f"A1 local {a_n} tokens; requesting (max_tokens=1)...", flush=True)
            with _post(
                args.port,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": a_text}],
                    "max_tokens": 1,
                    "temperature": 0,
                },
            ) as r:
                a_usage = json.load(r).get("usage", {})
            print(
                f"A1 done: server prompt_tokens={a_usage.get('prompt_tokens')}",
                flush=True,
            )
            landed = wait_for_ssd_landing(
                srv_log, max(100_000, args.tokens_a // 2), 240, "A1"
            )
            if landed is None:
                return fail(
                    "A1's checkpoint never landed on the SSD tier (RAM tier too big? "
                    "lower --apc-memory-gb or raise --tokens-a)"
                )
            print(f"A1's checkpoint on SSD: {landed} tokens", flush=True)
            seed_n = {"text": a_text}

            runners = {"beside": run_beside, "lone": run_lone, "store": run_store}
            results: list[dict] = []
            for idx, case in enumerate(cases):
                if idx and case != "store":
                    # Re-seed before every case but the first -- and never for the store case,
                    # whose cold row needs no seed entry. A case's row-end store can
                    # supersede the seed entry, and the superseding checkpoint has no cut
                    # inside the shared seed range, so the next case's lookup would find no
                    # SSD files and run cold (before3's store case: a 56.5 s cold prefill,
                    # B finished before A4's release window, fail closed). The re-seed is
                    # either a cold prefill whose >=100K-token interval checkpoint lands
                    # synchronously (inline -- bigger than the RAM tier -- on disk when the
                    # POST returns), or, when the previous case's final checkpoint was
                    # dropped and the seed entry survived, a fast HIT (before4's lone
                    # re-seed: hit 190464, 383 ms, stored nothing new -- its landing wait
                    # timed out on a tier that was already servable). No landing wait here:
                    # the case's own fail-closed "APC lookup phases (SSD hit" check is the
                    # validator either way.
                    print(f"re-seeding before {case}...", flush=True)
                    with _post(
                        args.port,
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": a_text}],
                            "max_tokens": 1,
                            "temperature": 0,
                        },
                    ) as r:
                        json.load(r)
                rec = runners[case](case, args.port, model, scale, srv_log, seed_n)
                if rec is None:
                    return fail(f"case {case} failed closed")
                results.append(rec)
                with (outdir / "s65c.jsonl").open("w") as f:
                    for r in results:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                brief = {
                    k: v for k, v in rec.items() if k not in ("window_log", "b_gaps")
                }
                print(
                    f"case {case}: {json.dumps(brief, ensure_ascii=False)}", flush=True
                )

            summary = {
                "probe": "s65c-restore-beside-decode",
                "scale": scale,
                "tokens_a": args.tokens_a,
                "apc_memory_gb": args.apc_memory_gb,
                "cases": results,
                "finished": time.time(),
            }
            (outdir / "s65c.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=1)
            )
            return 0
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv.kill()


if __name__ == "__main__":
    sys.exit(main())
