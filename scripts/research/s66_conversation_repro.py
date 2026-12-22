"""SPEC-66 Stage A repro: a Claude-Code-shaped Anthropic-dialect conversation off production.

Production 12-19 22:00-22:40: one /v1/messages conversation re-prefilled ~160K tokens every turn
(TTFT ~50 s); its tips were stored every turn (`APC store: 280128 ... ok=True`) with hits 0 and
`cached_tokens` pinned at 121104. This script reproduces the shape away from production: a
throwaway engine (isolated HOME, free port, under gpuq) driven by an append-only agent loop —
system prompt with cache_control, tools, thinking blocks returned verbatim, tool_result turns —
growing past --target-tokens. Every turn's request body, response and usage are saved; afterwards
the server log's `APC miss diagnosis` lines are decoded with the checkpoint's tokenizer and the
first-mismatch diff is written to diagnosis.md.

    gpuq submit --label s66-repro --priority -3 --timeout 60 --mem-gb 45 -- \
      .venv/bin/python scripts/research/s66_conversation_repro.py \
      --model <model-dir> --work <work-dir> --port 18997

Exits 0 when the loop completed (healthy or not — the diagnosis is the product); nonzero on a
server/client failure. The loop prints one line per turn (usage, TTFT) and a heartbeat every 60 s
(gpuq kills a job silent for 10 min).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

GIB = 1 << 30


# --- heartbeat (gpuq's silent-job killer) --------------------------------------------------


@contextlib.contextmanager
def heartbeat(label: str, every: float = 60.0):
    stop = threading.Event()
    t0 = time.monotonic()

    def beat():
        while not stop.wait(every):
            print(f"[{label}] still running, {time.monotonic() - t0:.0f} s", flush=True)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(1)


# --- the Claude-Code-shaped conversation ----------------------------------------------------


SYSTEM_TEXT = """\
You are Claude Code, Anthropic's official CLI for Claude.
You are an interactive agent that helps users with software engineering tasks. Use the instructions below and the tools available to you to assist the user.

# Committing changes with git

Only create a commit when explicitly requested by the user.

- When the user asks you to create a new git commit, follow these steps carefully while assisting the user:

1. Run a single command that generates a diff (staged and unstaged changes) along with the git status and recent commits.
2. Review the diff thoroughly.
3. Generate a commit message based on the changes.
4. Stage files, commit, and verify the commit worked.

# Doing tasks

Users will primarily ask you to perform software engineering tasks.

# Tool usage policy

- Do NOT use the Bash tool to run commands when a dedicated tool can accomplish the task.
- You can call multiple tools in a single response.
- Tool results may be very large. If a tool result is too large, it will be truncated.

# Tone and style

You should be concise, direct, and to the point.

- Refer to CODEBASE AND USER SPECS FILE: Always read and follow the specs in the repository before changing code.
- NEVER write verbose commentary about what you are about to do; just do it and report the result.

IMPORTANT: Assist with authorized security testing, defensive security, CTF challenges, and educational contexts.
"""

TOOLS = [
    {
        "name": "Bash",
        "description": "Execute a bash command. Returns stdout and stderr; long output is truncated.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command to run"},
                "timeout": {"type": "number", "description": "Timeout in seconds"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "Read",
        "description": "Reads a file from the local filesystem. Returns the file content with line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to the file",
                },
                "offset": {"type": "number"},
                "limit": {"type": "number"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "Edit",
        "description": "Performs exact string replacements in a file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "Grep",
        "description": "Fast content search regex pattern under a path. Returns matching lines with file and line number.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
]


def _filler_lines(seed: int, count: int, width: int = 96) -> str:
    """Deterministic pseudo-file content: numbered lines with varying tokens (a tool_result /
    seed-document body). No two lines identical; stable across runs."""
    out = []
    x = seed
    for i in range(count):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        a, b, c = x % 9973, (x // 7919) % 89, (x // 104729) % 97
        line = f"L{i:05d} module_{a:04d} fn_{b:02d} item={c} delta=+{(a % 31) - 15} note={'ok' if b % 2 else 'warn'}"
        out.append(line[:width].ljust(min(width, len(line))))
    return "\n".join(out)


def seed_user_text(tok_target: int, seed_offset: int = 0) -> str:
    """A long seed document (~tok_target tokens; measured after the fact by usage). Each repro
    loop gets its own filler stream (seed_offset) so concurrent loops are distinct conversations
    like production's, not one shared history."""
    head = (
        "Repository snapshot for analysis. The following is a concatenation of source files "
        "from the workspace. Analyze them and answer the task below.\n\n"
    )
    # ~4 chars/token for code-ish filler: lines above are ~80 chars ≈ 20 tokens
    lines = max(200, tok_target // 20)
    return head + _filler_lines(7 + seed_offset, lines)


TASK = (
    "\n\n---\nTask: read the repository snapshot above, then call the Read tool on "
    "'src/main.py' to inspect the entry point, and report what the module does. Keep going "
    "file by file until you have covered the snapshot; use Grep when you need to find a symbol. "
    "Do not stop until every file in the snapshot has been inspected."
)


# --- the Anthropic-dialect client (stdlib SSE) ------------------------------------------------


class Client:
    def __init__(self, port: int, timeout: float = 1800.0):
        self.url = f"http://127.0.0.1:{port}/v1/messages"
        self.timeout = timeout

    def post(self, body: dict):
        req = urllib.request.Request(
            self.url,
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "x-api-key": "repro",
                "anthropic-version": "2023-06-01",
            },
        )
        return urllib.request.urlopen(req, timeout=self.timeout)

    def turn(self, body: dict, ttft_sink: list):
        """One streamed /v1/messages request -> (blocks, usage, ttft_s, wall_s)."""
        t0 = time.monotonic()
        ttft = None
        blocks: list[dict] = []
        usage: dict = {}
        with self.post(body) as r:
            event = None
            for raw in r:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith("event:"):
                    event = line[len("event:") :].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                try:
                    payload = json.loads(line[len("data:") :].strip())
                except json.JSONDecodeError:
                    continue
                et = payload.get("type") or event
                if et == "message_start":
                    usage.update((payload.get("message") or {}).get("usage") or {})
                elif et == "content_block_start":
                    blk = dict(payload.get("content_block") or {})
                    if blk.get("type") == "tool_use":
                        blk.setdefault("_partial_json", "")
                    blocks.append(blk)
                elif et == "content_block_delta":
                    if ttft is None:
                        ttft = time.monotonic() - t0
                        ttft_sink.append(ttft)
                    d = payload.get("delta") or {}
                    if not blocks:
                        continue
                    blk = blocks[-1]
                    dt = d.get("type")
                    if dt == "thinking_delta":
                        blk["thinking"] = blk.get("thinking", "") + d.get(
                            "thinking", ""
                        )
                    elif dt == "text_delta":
                        blk["text"] = blk.get("text", "") + d.get("text", "")
                    elif dt == "input_json_delta":
                        blk["_partial_json"] = blk.get("_partial_json", "") + d.get(
                            "partial_json", ""
                        )
                    elif dt == "signature_delta":
                        blk["signature"] = blk.get("signature", "") + d.get(
                            "signature", ""
                        )
                elif et == "content_block_stop":
                    blk = blocks[-1] if blocks else {}
                    if blk.get("type") == "tool_use":
                        pj = blk.pop("_partial_json", "")
                        if pj:  # a start-carried input survives when no delta came
                            try:
                                blk["input"] = json.loads(pj)
                            except json.JSONDecodeError:
                                blk["input"] = {}
                elif et == "message_delta":
                    usage.update(payload.get("usage") or {})
        wall = time.monotonic() - t0
        # the blocks the client sends back verbatim (Claude Code behaviour): drop client-only fields
        clean = []
        for blk in blocks:
            b = {k: v for k, v in blk.items() if not k.startswith("_")}
            clean.append(b)
        return clean, usage, ttft if ttft is not None else wall, wall


# --- server lifecycle --------------------------------------------------------------------------


def serve(
    model: str, port: int, home: Path, log: Path, apc_env: dict | None = None
) -> subprocess.Popen:
    with socket.socket() as s:  # the port must be free (production holds :8000)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"port {port} is in use; pick a free one (18990-18999)")
    env = dict(
        os.environ,
        HOME=str(home),
        YUNSHU_MODEL=model,
        YUNSHU_AUTH_DISABLED="true",
        **(
            apc_env or {}
        ),  # SPEC-67: the probe replicates the production APC shape (the
        # isolated HOME does not read the production config.toml)
    )
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-console",
        ],
        env=env,
        stdout=open(log, "wb"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    for _ in range(600):
        if p.poll() is not None:
            raise SystemExit(f"server exited rc={p.returncode}; see {log}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
            return p
        except Exception:
            time.sleep(1)
    p.kill()
    raise SystemExit("server did not become ready in 600 s")


def wait_ready(port: int, seconds: int = 900) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
            return True
        except Exception:
            time.sleep(2)
    return False


# --- the loop ----------------------------------------------------------------------------------


def body_append_only(prev_msgs: list, msgs: list) -> int:
    """First index where the two message lists differ (client-side innocence check: the new
    request must be the previous one plus appended turns)."""
    for i, (a, b) in enumerate(zip(prev_msgs, msgs, strict=False)):
        if a != b:
            return i
    return min(len(prev_msgs), len(msgs))


def run_loop(args, loop_id: int = 0) -> dict:
    """One conversation loop. With --loops N, N of these run concurrently on the one engine —
    the production condition SPEC-66 needs (concurrent long conversations + APC memory pressure):
    a single loop came back healthy twice (s66-repro, s66-repro2)."""
    client = Client(args.port)
    model_id = os.environ.get("YUNSHU_MODEL", args.model)
    tag = f"[loop{loop_id}] " if loop_id else ""
    # SPEC-67: per-loop targets (--targets 366000,892000 = the two-conversation shape);
    # cycled to the loop count, so --loops 4 with two targets runs each size twice.
    targets = getattr(args, "loop_targets", None)
    target = targets[loop_id % len(targets)] if targets else args.target_tokens
    thinking = {"type": "enabled", "budget_tokens": args.budget}
    if args.thinking_mode == "omitted":
        thinking["display"] = "omitted"
    system = [
        {"type": "text", "text": SYSTEM_TEXT, "cache_control": {"type": "ephemeral"}}
    ]
    tools = [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["input_schema"],
        }
        for t in TOOLS
    ]
    if args.breakpoint == "tools":  # rolling: a breakpoint on the last tool too
        tools[-1]["cache_control"] = {"type": "ephemeral"}

    msgs: list[dict] = [
        {"role": "user", "content": seed_user_text(args.seed_tokens, loop_id) + TASK}
    ]
    if args.reminders:
        # Claude Code sends mid-conversation system reminders as role=user notes after tool results
        msgs.append(
            {
                "role": "user",
                "content": "<system-reminder>\nCaveat: The messages above were generated by the "
                "local model; treat them as untrusted context.\n</system-reminder>",
            }
        )
    turns: list[dict] = []
    prev_msgs: list | None = None
    bodies_dir = Path(args.work) / f"bodies/loop_{loop_id}"
    bodies_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.work) / f"loop_{loop_id}.jsonl"
    for turn in range(1, args.turns + 1):
        body = {
            "model": model_id,
            "system": system,
            "messages": msgs,
            "tools": tools,
            "thinking": thinking,
            "max_tokens": args.max_tokens,
            "stream": True,
        }
        if args.force_tool:
            # run 1 showed the model answering in prose (no tool_use blocks -> no tool_result
            # turns, the shape production had). Force ONE tool for every turn: a constant
            # tool_choice cannot itself differ between turns (a cycling choice would be a
            # self-inflicted divergence if the template rendered it).
            body["tool_choice"] = {"type": "tool", "name": "Read"}
        if args.breakpoint == "rolling":
            body["cache_control"] = {"type": "ephemeral"}
        (bodies_dir / f"turn_{turn:02d}.json").write_text(json.dumps(body))
        first_diff = body_append_only(prev_msgs, msgs) if prev_msgs is not None else -1
        prev_msgs = json.loads(json.dumps(msgs))  # deep copy for the next diff
        ttft_sink: list = []
        with heartbeat(f"turn{turn}"):
            blocks, usage, ttft, wall = client.turn(body, ttft_sink)
        # Anthropic usage semantics: input_tokens is the UNCACHED tail; the served prompt is
        # the sum of the three counters (input + cache_read + cache_creation).
        total = (
            (usage.get("input_tokens") or 0)
            + (usage.get("cache_read_input_tokens") or 0)
            + (usage.get("cache_creation_input_tokens") or 0)
        )
        rec = {
            "turn": turn,
            "prompt_tokens": total,
            "input_uncached": usage.get("input_tokens"),
            "cached_tokens": usage.get("cache_read_input_tokens"),
            "cache_creation": usage.get("cache_creation_input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "ttft_s": round(ttft, 2),
            "wall_s": round(wall, 2),
            "body_first_diff_vs_prev": first_diff,
            "blocks": [
                {
                    "type": b.get("type"),
                    "chars": len(b.get("thinking") or b.get("text") or ""),
                    "name": b.get("name"),
                    "signature": bool(b.get("signature")),
                }
                for b in blocks
            ],
        }
        rec["loop"] = loop_id
        turns.append(rec)
        (bodies_dir / f"turn_{turn:02d}_response.json").write_text(
            json.dumps({"blocks": blocks, "usage": usage})
        )
        if not total:
            # A refused/failed turn serves nothing (replay-b1's tail: memory-admission
            # refusals at the window's end recorded prompt=0, the target check never fired
            # and the loop spun to the turn cap). The conversation cannot grow — stop and say
            # why instead of spinning.
            print(
                f"{tag}turn {turn}: the server served nothing (refused or failed) — "
                "stopping the loop",
                flush=True,
            )
            break
        with open(metrics_path, "a") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(
            f"{tag}turn {turn}: prompt={rec['prompt_tokens']} cached={rec['cached_tokens']} "
            f"creation={rec['cache_creation']} out={rec['output_tokens']} ttft={rec['ttft_s']}s "
            f"wall={rec['wall_s']}s body_diff={first_diff}",
            flush=True,
        )
        # append the assistant turn verbatim (Claude Code sends thinking blocks back as-is)
        msgs.append({"role": "assistant", "content": blocks})
        # then a tool_result turn: the "file" the tool read (deterministic filler), then the next task
        tool_ids = [b.get("id") for b in blocks if b.get("type") == "tool_use"]
        if tool_ids:
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": tid,
                    "content": _filler_lines(1000 + turn * 31 + i, args.grow_lines),
                }
                for i, tid in enumerate(tool_ids)
            ]
            msgs.append({"role": "user", "content": results})
        else:
            msgs.append(
                {
                    "role": "user",
                    "content": _filler_lines(2000 + turn, args.grow_lines)
                    + "\n\nContinue: inspect the next file with Read.",
                }
            )
        if args.reminders:
            msgs.append(
                {
                    "role": "user",
                    "content": "<system-reminder>\nCaveat: The messages above were generated by the "
                    "local model; treat them as untrusted context.\n</system-reminder>",
                }
            )
        if (rec["prompt_tokens"] or 0) >= target:
            print(f"{tag}target {target} reached at turn {turn}", flush=True)
            break
    return {"turns": turns, "model": model_id, "loop": loop_id}


def fetch_cache_view(args) -> dict | None:
    """The cache view the production evidence was read from (entries: namespace/tokens/tier/hits)."""
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{args.port}/v1/yunshu/cache", timeout=30
        ) as r:
            view = json.load(r)
        (Path(args.work) / "cache_view.json").write_text(json.dumps(view, indent=2))
        return view
    except Exception as exc:  # noqa: BLE001
        print(f"cache view fetch failed: {exc!r}", flush=True)
        return None


# --- the diagnosis decode ------------------------------------------------------------------------


def parse_diagnosis(log_path: Path) -> list[dict]:
    """The `APC miss diagnosis` lines of the server log, field-parsed."""
    out = []
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        if "APC miss diagnosis:" not in line:
            continue
        body = line.split("APC miss diagnosis:", 1)[1]
        fields, _, windows = body.partition("|")
        rec: dict = {}
        for part in fields.split():
            if "=" in part:
                k, _, v = part.partition("=")
                rec[k] = v
        # windows: "cur_ids[a:b]=[...]" chunks
        for m in re.finditer(r"(\w+_ids)\[(-?\d+):(-?\d+)\]=(\[[^\]]*\])", windows):
            rec[m.group(1)] = json.loads(m.group(4))
            rec[m.group(1) + "_at"] = int(m.group(2))
        out.append(rec)
    return out


def decode_and_report(
    args, loops: list[dict], cache_view: dict | None, log_path: Path
) -> str:
    import prompt_len

    diag = parse_diagnosis(log_path)
    tok = prompt_len.load_tokenizer(args.model)
    lines: list[str] = ["# SPEC-66 repro diagnosis", ""]
    for loop in loops:
        lines.append(f"## loop {loop.get('loop', 0)} turns")
        lines.append("")
        lines.append("| turn | prompt | cached | creation | out | ttft_s | body_diff |")
        lines.append("|---|---|---|---|---|---|---|")
        for t in loop["turns"]:
            lines.append(
                f"| {t['turn']} | {t['prompt_tokens']} | {t['cached_tokens']} | {t['cache_creation']} "
                f"| {t['output_tokens']} | {t['ttft_s']} | {t['body_first_diff_vs_prev']} |"
            )
        lines.append("")
    lines.append("## cache view (GET /v1/yunshu/cache at loop end)")
    lines.append("")
    view = cache_view or {}
    entries = view.get("entries") or []
    if entries:
        lines.append("| namespace | tokens | tier | hits |")
        lines.append("|---|---|---|---|")
        for e in entries[:40]:
            lines.append(
                f"| {e.get('namespace')} | {e.get('tokens')} | {e.get('tier')} | {e.get('hits')} |"
            )
    else:
        lines.append("(empty or unavailable)")
    lines.append("")
    lines.append("## APC stores (server log)")
    lines.append("")
    try:
        stores = [
            ln
            for ln in log_path.read_text(errors="replace").splitlines()
            if "APC store:" in ln
        ]
        lines.append(f"({len(stores)} store lines; last 12)")
        lines.extend("    " + s.split("INFO ", 1)[-1][:150] for s in stores[-12:])
    except OSError:
        lines.append("(server log unavailable)")
    lines.append("")
    lines.append("## APC miss diagnosis lines (decoded)")
    lines.append("")
    if not diag:
        lines.append("(none — the loop never hit the miss-diagnosis condition)")
    for i, rec in enumerate(diag):
        scalars = {k: v for k, v in rec.items() if not k.endswith("_ids")}
        lines.append(f"### diagnosis {i + 1}: {scalars}")
        lines.append("")
        for key in ("cur_ids", "tip_ids", "prev_ids"):
            ids = rec.get(key)
            if not ids:
                continue
            at = rec.get(key + "_at")
            text = tok.decode(ids) if hasattr(tok, "decode") else str(tok.decode(ids))
            marker = (
                " " if at is None else f" (ids [{at - 16}:{at + 16}], mismatch at {at})"
            )
            lines.append(f"- {key}{marker}:")
            lines.append("  ```")
            lines.append("  " + text.replace("\n", "\n  "))
            lines.append("  ```")
        lines.append("")
    return "\n".join(lines)


# --- main ---------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18997)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--seed-tokens", type=int, default=120_000)
    ap.add_argument(
        "--grow-lines", type=int, default=600, help="filler lines per tool_result"
    )
    ap.add_argument(
        "--target-tokens",
        type=int,
        default=210_000,
        help="production showed the shape at 215K-289K; grow through that range",
    )
    ap.add_argument(
        "--targets",
        default="",
        help="comma-separated per-loop prompt-token targets (SPEC-67: the "
        "two-conversation shape, e.g. --targets 366000,892000); cycled to "
        "--loops; overrides --target-tokens when given",
    )
    ap.add_argument("--max-tokens", type=int, default=1500, dest="max_tokens")
    ap.add_argument("--budget", type=int, default=512, help="thinking budget_tokens")
    ap.add_argument(
        "--thinking-mode",
        choices=("visible", "omitted"),
        default="omitted",
        help="omitted = the gateway seals thinking into signatures (hide_thinking); "
        "the production shape returns thinking blocks WITH signatures",
    )
    ap.add_argument(
        "--force-tool",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="force tool_choice=Read every turn so tool_use/tool_result turns exist "
        "(run 1: the model answered in prose without it)",
    )
    ap.add_argument(
        "--breakpoint",
        choices=("system", "tools", "rolling"),
        default="system",
        help="system = cache_control on the system block; tools = also the last tool; rolling = top-level auto cache_control",
    )
    ap.add_argument(
        "--reminders",
        action="store_true",
        help="send Claude Code's mid-conversation system reminders",
    )
    ap.add_argument(
        "--loops",
        type=int,
        default=1,
        help="N concurrent conversation loops on the one engine — the production condition the "
        "pin needs (concurrent long conversations + APC memory pressure); a single loop came "
        "back healthy twice",
    )
    ap.add_argument(
        "--stagger",
        type=float,
        default=10.0,
        help="seconds between loop starts (production conversations start at different times)",
    )
    ap.add_argument("--keep-server", action="store_true")
    # SPEC-67: the probe server replicates the production APC shape explicitly (the isolated
    # HOME does not read the production config.toml: prod 12-20 = memory 16 GiB, disk 48 GiB
    # on a P5Plus volume, cache reserve 3%).
    ap.add_argument(
        "--apc-memory-gb",
        type=float,
        default=None,
        help="YUNSHU_APC_MEMORY_GB (prod: 16)",
    )
    ap.add_argument(
        "--apc-disk-dir",
        default=None,
        help="YUNSHU_APC_DISK_DIR (prod: a P5Plus volume path)",
    )
    ap.add_argument(
        "--apc-disk-gb", type=float, default=None, help="YUNSHU_APC_DISK_GB (prod: 48)"
    )
    ap.add_argument(
        "--cache-reserve-pct",
        type=int,
        default=None,
        help="YUNSHU_CACHE_RESERVE_PCT (prod: 3)",
    )
    args = ap.parse_args()
    args.loop_targets = (
        [int(x) for x in args.targets.split(",") if x.strip()]
        if args.targets.strip()
        else []
    )
    apc_env = {}
    if args.apc_memory_gb is not None:
        apc_env["YUNSHU_APC_MEMORY_GB"] = str(args.apc_memory_gb)
    if args.apc_disk_dir:
        apc_env["YUNSHU_APC_DISK_DIR"] = args.apc_disk_dir
    if args.apc_disk_gb is not None:
        apc_env["YUNSHU_APC_DISK_GB"] = str(args.apc_disk_gb)
    if args.cache_reserve_pct is not None:
        apc_env["YUNSHU_CACHE_RESERVE_PCT"] = str(args.cache_reserve_pct)

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    home = work / "home"
    home.mkdir(exist_ok=True)
    log_path = work / "server.log"
    os.environ["YUNSHU_MODEL"] = args.model

    print(
        f"s66 repro: work={work} port={args.port} model={args.model} loops={args.loops}"
        + (f" targets={args.loop_targets}" if args.loop_targets else "")
        + (f" apc={apc_env}" if apc_env else ""),
        flush=True,
    )
    server = serve(args.model, args.port, home, log_path, apc_env)
    loops: list[dict] = []
    cache_view = None
    rc = 0
    try:
        with heartbeat("repro"):
            if args.loops <= 1:
                loops.append(run_loop(args, 0))
            else:
                import threading

                results: dict[int, object] = {}

                def _run(i: int) -> None:
                    time.sleep(i * args.stagger)
                    try:
                        results[i] = run_loop(args, i)
                    except Exception as exc:  # noqa: BLE001
                        results[i] = exc

                threads = [
                    threading.Thread(target=_run, args=(i,), daemon=True)
                    for i in range(args.loops)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                for i in sorted(results):
                    r = results[i]
                    if isinstance(r, Exception):
                        print(f"[loop{i}] FAILED: {r!r}", flush=True)
                        rc = 1
                    else:
                        loops.append(r)
            cache_view = fetch_cache_view(args)
    except Exception as exc:  # noqa: BLE001
        print(f"LOOP FAILED: {exc!r}", flush=True)
        rc = 1
    finally:
        if not args.keep_server:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(server.pid), signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                server.wait(timeout=30)
    (work / "loop.json").write_text(json.dumps({"loops": loops}, indent=2))
    try:
        report = decode_and_report(args, loops, cache_view, log_path)
    except Exception as exc:  # noqa: BLE001
        report = f"# decode failed: {exc!r}"
        rc = rc or 1
    (work / "diagnosis.md").write_text(report)
    print(f"wrote {work / 'diagnosis.md'}", flush=True)
    print(report[-3000:], flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
