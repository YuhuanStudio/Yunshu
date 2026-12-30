"""A real-server check of the resumable SSD restore (SPEC-58c): what a decoding row feels while another request restores a
long conversation from the SSD tier, base tree vs candidate tree on the same checkpoint.

Per arm (a fresh server each, SSD tier on a scratch dir, RAM tier tiny so the checkpoint lives on the SSD):
  1. request A: a long document (``--tokens``), max_tokens 1: its checkpoint is written to the SSD tier;
  2. a row B starts decoding (streamed, long reply); once it has ``--lead`` tokens, request A2 = A + a short question
     arrives: its prefix hit is the SSD checkpoint, restored while B decodes;
  3. B's inter-token gaps are cut at A2's send time and at A2's first token: the gaps in between are what the restore costs B.
The server log is searched for the engagement lines (``APC restore ticket`` in the candidate; ``APC disk restore (chunked)``
in both) and A2's reply must report the restored prefix (cached_tokens); an arm whose restore did not happen on the SSD
tier fails the run (nothing to compare). Run through gpuq (``--quiet``); the servers are killed on every exit.

    python apc_restore_beside_decode.py --arm base=/tree --arm cand=/tree --model /path --out r.jsonl --port 18991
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
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402


def gaps(stamps: list[float], t_from: float, t_to: float) -> dict:
    """Inter-token gap statistics (ms) of the stamps whose closing token arrived in [t_from, t_to]."""
    inside = [
        b - a for a, b in zip(stamps, stamps[1:], strict=False) if t_from <= b <= t_to
    ]
    outside = [b - a for a, b in zip(stamps, stamps[1:], strict=False) if b < t_from]
    ordered = sorted(inside)

    def p(q):
        return (
            round(ordered[min(len(ordered) - 1, int(q * len(ordered)))] * 1000, 1)
            if ordered
            else 0.0
        )

    worst = max(
        (
            (b - a, a, b)
            for a, b in zip(stamps, stamps[1:], strict=False)
            if t_from <= b <= t_to
        ),
        default=None,
    )
    clock = time.time() - time.perf_counter()
    return dict(
        # wall-clock start and end of the longest gap, to line it up with the server log's timestamps
        worst_gap_epoch=[round(worst[1] + clock, 3), round(worst[2] + clock, 3)]
        if worst
        else None,
        n=len(inside),
        max_ms=round(max(inside) * 1000, 1) if inside else 0.0,
        p50_ms=p(0.5),
        p99_ms=p(0.99),
        baseline_p50_ms=round(sorted(outside)[len(outside) // 2] * 1000, 1)
        if outside
        else 0.0,
        over_60ms=sum(1 for g in inside if g > 0.06),
    )


def stream_chat(
    url: str,
    messages: list,
    max_tokens: int,
    stamps: list[float],
    done: threading.Event,
    text: list[str],
    head: list[str],
) -> None:
    """Stream one reply: ``stamps`` gets a time per delta that carries text, ``text`` the pieces, ``head`` the first raw
    lines (or the exception), so a row that never streams says why."""
    body = json.dumps(
        dict(
            model="m",
            messages=messages,
            max_tokens=max_tokens,
            temperature=0,
            stream=True,
            enable_thinking=False,
        )
    ).encode()
    req = urllib.request.Request(
        url + "/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if len(head) < 4:
                    head.append(line[:300])
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                try:
                    delta = json.loads(line[5:])["choices"][0].get("delta") or {}
                except (ValueError, KeyError, IndexError):
                    continue
                piece = "".join(
                    v for k, v in delta.items() if k != "role" and isinstance(v, str)
                )
                if piece:
                    stamps.append(time.perf_counter())
                    text.append(piece)
    except Exception as exc:  # noqa: BLE001
        head.append(f"EXC {type(exc).__name__}: {exc}")
    finally:
        done.set()


def chat_plain(url, messages, max_tokens):
    """Greedy non-streaming chat with thinking off: the reply text (content, else reasoning) so it can be compared."""
    body = json.dumps(
        dict(
            model="m",
            messages=messages,
            max_tokens=max_tokens,
            temperature=0,
            enable_thinking=False,
        )
    ).encode()
    req = urllib.request.Request(
        url + "/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    t0 = time.time()
    data = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    msg = data["choices"][0]["message"]
    text = (
        msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
    )
    return text, data.get("usage", {}), time.time() - t0


def launch(name, tree, model, port, disk_dir, out):
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_APC_DISK="1",
        YUNSHU_APC_DISK_DIR=str(disk_dir),
        YUNSHU_APC_MEMORY_GB="0.25",
    )
    log_path = f"{os.path.splitext(out)[0]}_{name}.log"
    log = open(log_path, "w")  # noqa: SIM115
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--model",
            model,
            "--port",
            str(port),
        ],
        cwd=tree,
        env=_hermetic.server_env(declared=env),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(900):
        try:
            urllib.request.urlopen(url + "/v1/models", timeout=2)
            return proc, url, log, log_path
        except Exception as exc:  # noqa: BLE001
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{name}: exited rc={proc.returncode}: {Path(log_path).read_text()[-400:]}"
                ) from exc
            time.sleep(1)
    raise RuntimeError(f"{name}: not ready")


def shutdown(proc, log):
    for sig in (2, 9):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(60)
            break
        except Exception:  # noqa: BLE001
            continue
    log.close()


def engagement(log_path: str) -> dict:
    text = Path(log_path).read_text(errors="replace")
    done = re.findall(
        r"APC restore ticket done: (\d+) tokens, (\d+) step\(s\), (\d+) ms of steps \(longest (\d+) ms\)",
        text,
    )
    return dict(
        ticket_started=len(re.findall(r"APC restore ticket: \d+-token", text)),
        ticket_done=[
            dict(tokens=int(a), steps=int(b), total_ms=int(c), longest_ms=int(d))
            for a, b, c, d in done
        ],
        ticket_failed=len(re.findall(r"APC restore ticket failed", text)),
        chunked_restores=len(re.findall(r"APC disk restore \(chunked\)", text)),
        prefetch_reads=len(re.findall(r"APC prefetch: \d+ file", text)),
    )


def run_arm(name, tree, a):
    from apc_branch_ab import SYSTEM, cached_of, chat
    from memory_ab import code_doc

    disk_dir = Path(a.dir) / f"apc-{name}-{time.time_ns()}"
    disk_dir.mkdir(parents=True)
    proc, url, log, log_path = launch(name, tree, a.model, a.port, disk_dir, a.out)
    try:
        doc = code_doc(4242, a.tokens)
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": doc + "\nName one function."},
        ]
        chat(
            url, [{"role": "user", "content": code_doc(1, 400)}], 4
        )  # warm-up on a prompt nobody shares
        # A and A2 go through the same template settings (thinking off), or the prompts diverge at the template and nothing restores
        _, usage_a, secs_a = chat_plain(url, msgs, 1)
        time.sleep(a.settle)  # the writer hands the checkpoint to the SSD
        stamps: list[float] = []
        b_text: list[str] = []
        b_err: list[str] = []
        done = threading.Event()
        b_msgs = [
            {
                "role": "user",
                "content": "Count from 1 to 3000, one number per line, nothing else.",
            }
        ]
        thread = threading.Thread(
            target=stream_chat,
            args=(url, b_msgs, a.reply_tokens, stamps, done, b_text, b_err),
            daemon=True,
        )
        thread.start()
        deadline = time.time() + 120
        while len(stamps) < a.lead and not done.is_set() and time.time() < deadline:
            time.sleep(0.05)
        if len(stamps) < a.lead:
            raise RuntimeError(
                f"{name}: row B produced {len(stamps)} of {a.lead} tokens before the restore request "
                f"(stream ended: {done.is_set()}); stream head: {b_err}"
            )
        t_send = time.perf_counter()
        follow = msgs + [
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "And another?"},
        ]
        a2_text, usage2, secs2 = chat_plain(url, follow, a.a2_tokens)
        t_back = time.perf_counter()
        done.wait(timeout=300)
        record = dict(
            arm=name,
            tokens_a=usage_a.get("prompt_tokens"),
            a_cold_s=round(secs_a, 2),
            a2_prompt=usage2.get("prompt_tokens"),
            a2_cached=cached_of(usage2),
            a2_s=round(secs2, 2),
            b_tokens=len(stamps),
            a2_text=a2_text,
            b_text_head="".join(b_text)[:600],
            gaps=gaps(stamps, t_send, t_back),
            **engagement(log_path),
        )
        return record
    finally:
        shutdown(proc, log)
        shutil.rmtree(disk_dir, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=tree")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=150_000)
    ap.add_argument("--a2-tokens", type=int, default=24)
    ap.add_argument("--lead", type=int, default=40)
    ap.add_argument("--reply-tokens", type=int, default=4000)
    ap.add_argument("--settle", type=float, default=20.0)
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--dir", default=str(host.BUILD_ROOT / "s58c-probe"))
    ap.add_argument("--out", required=True, help="result file, JSON lines (.jsonl)")
    a = ap.parse_args(argv)
    if not a.out.endswith(".jsonl"):
        raise SystemExit("--out must be a .jsonl file")
    rc = 0
    records: list[dict] = []
    invalid = False
    with open(a.out, "w") as out:
        for spec in a.arm:
            name, tree = spec.split("=", 1)
            record = run_arm(name, tree, a)
            print(json.dumps(record), flush=True)
            out.write(json.dumps(record) + "\n")
            out.flush()
            records.append(record)
            problems = []
            if record["a2_cached"] < 0.9 * (record["a2_prompt"] or 1):
                problems.append(
                    f"a2_cached {record['a2_cached']} of {record['a2_prompt']} prompt tokens (< 90%)"
                )
            if record["chunked_restores"] < 1:
                problems.append("no chunked SSD restore in the server log")
            if name == "cand" and record["ticket_started"] != 1:
                problems.append(f"ticket_started={record['ticket_started']} (want 1)")
            if problems:
                print(
                    f"arm {name}: INVALID, nothing is judged: {'; '.join(problems)}",
                    file=sys.stderr,
                )
                invalid = True
                rc = 1
    if len(records) == 2 and not invalid:
        same_a2 = records[0]["a2_text"] == records[1]["a2_text"]
        n = min(len(records[0]["b_text_head"]), len(records[1]["b_text_head"]))
        same_b = records[0]["b_text_head"][:n] == records[1]["b_text_head"][:n]
        print(
            json.dumps(dict(a2_text_identical=same_a2, b_text_head_identical=same_b)),
            flush=True,
        )
        if not same_a2 or not records[0]["a2_text"]:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
