"""Drive the SPEC-67 paths on a real server and compare every reply with a cold one (R2-MEMORY; run under gpuq).

    qwen4_spec67_paths.py --model DIR --work DIR --out F.json [--ctx 65536]

Server lifetimes, every reply greedy, 256 tokens with logprobs, on open-ended prompts:

- cold (prefix cache off): the reference replies;
- ordinary (RAM only, copied checkpoints, no adoption or serve): each prompt twice; the second, an ordinary clone restore,
  gives the measured drift a restore has on this model, and the limit is 3x its largest mean logprob difference;
- warm (RAM + SSD): two requests with one prefix while its write is in flight, a second turn adopted while the first turn's
  write is pending, a cancelled turn and that turn again; restart asks again from the files. Once with chunked writes off and
  once with them on (production);
- control: every saved checkpoint gets the recurrent states of the NEXT checkpoint of its conversation (the real defect), K/V
  and indexer untouched; every restored reply must be flagged, else the comparison cannot see this fault.

Exit 1 when a path did not engage, a reply is flagged, or a control reply is not.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import http.client
import json
import os
import random
import shutil
import signal
import sys
import time
import urllib.request
from pathlib import Path

PATHS = (
    "apc_lookup_served_inflight",
    "apc_lookup_adopted",
    "apc_adopted_while_write_pending",
    "apc_reference_capture",
)
MAX_TOKENS = 256
TIE_MARGIN = (
    0.1  # the cold run's top two this close: its second token is the same model
)
MIN_MATCHED = 64  # fewer matched tokens prove nothing: inconclusive
LIMIT_FACTOR = 3.0
LIMIT_FLOOR = 0.002  # an ordinary restore that matches to the last bit still leaves room for rounding
WORDS = (  # noqa: SIM905
    "harbor orchard lantern meridian cobalt thistle quarry ember willow tundra cipher beacon mosaic glacier saffron "
    "pilgrim anvil ledger falcon marsh violin copper cedar monsoon parchment compass reef bramble summit hollow"
).split()


def compare(cold: list, got: list) -> dict:
    """``{"status", "matched", "mean_abs"}`` of two greedy replies, each element ``(token, logprob, margin, runner_up)``.
    "ok": the same tokens (a divergence only at a cold near tie, onto the cold runner-up, after MIN_MATCHED tokens);
    "inconclusive": fewer than MIN_MATCHED matched before the end or such a tie; "diverged": anything else."""
    diffs: list[float] = []
    status = None
    for c, g in zip(cold, got, strict=False):
        if c[0] != g[0]:
            tie = c[2] < TIE_MARGIN and g[0] == c[3]
            status = (
                ("ok" if len(diffs) >= MIN_MATCHED else "inconclusive")
                if tie
                else "diverged"
            )
            break
        diffs.append(abs(c[1] - g[1]))
    if status is None:
        if len(cold) != len(got) and len(diffs) < min(len(cold), len(got)):
            status = "diverged"
        else:
            status = "ok" if len(diffs) >= MIN_MATCHED else "inconclusive"
            if len(cold) != len(got):
                status = "diverged"
    mean = sum(diffs) / len(diffs) if diffs else 0.0
    return {"status": status, "matched": len(diffs), "mean_abs": round(mean, 6)}


def flagged(result: dict, limit: float) -> bool:
    return result["status"] != "ok" or result["mean_abs"] > limit


def next_checkpoints(files: dict[str, list]) -> tuple[dict[str, str], list[str]]:
    """``files``: path -> token ids. ``(donors, ends)``: for every checkpoint with a longer one on the same tokens, the
    shortest such; and the checkpoints without one (the chain ends)."""
    donors: dict[str, str] = {}
    ends: list[str] = []
    for path, ids in files.items():
        longer = [
            (len(other), p)
            for p, other in files.items()
            if len(other) > len(ids) and other[: len(ids)] == ids
        ]
        if longer:
            donors[path] = min(longer)[1]
        else:
            ends.append(path)
    return donors, ends


def request(port: int, messages: list, cancel_after: float = 0.0) -> dict:
    body = json.dumps(
        {
            "model": "m",
            "messages": messages,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "logprobs": True,
            "top_logprobs": 2,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    conn.request(
        "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"status {resp.status}: {resp.read()[:300]!r}")
    text, usage, finished, tokens = "", None, False, []
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            finished = True
            break
        ev = json.loads(data)
        if "error" in ev:
            raise RuntimeError(f"stream error: {ev['error']}")
        choice = (ev.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        text += delta.get("content") or ""
        for e in (choice.get("logprobs") or {}).get("content") or []:
            top = e.get("top_logprobs") or []
            margin = top[0]["logprob"] - top[1]["logprob"] if len(top) > 1 else 99.0
            second = top[1]["token"] if len(top) > 1 else ""
            tokens.append((e["token"], e["logprob"], margin, second))
        usage = ev.get("usage") or usage
        if cancel_after and text:
            conn.close()
            return {"cancelled": True, "text": text}
    conn.close()
    if not (finished and usage):
        raise RuntimeError("incomplete stream")
    return {
        "text": text,
        "tokens": tokens,
        "wall": round(time.perf_counter() - t0, 2),
        "prompt_tokens": usage["prompt_tokens"],
        "cached": int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ),
    }


def counters(port: int) -> dict:
    status = json.load(
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/yunshu/status", timeout=30)
    )
    opt = status.get("optimizations") or {}
    return {k: (opt.get(k) or {}).get("count", 0) for k in opt}


def swap_states(root: str) -> dict:
    """The control: each checkpoint takes the recurrent states (the ``arrays`` entries) of the next checkpoint on its
    tokens; the chain ends are deleted so restores land on the changed files. ``{"changed": n, "deleted": n}``."""
    import mlx.core as mx

    paths = sorted(str(p) for p in Path(root).rglob("exact_*.safetensors"))
    loaded = {p: mx.load(p, return_metadata=True) for p in paths}
    files = {
        p: [int(t) for t in meta["token_ids"].split(",")]
        for p, (_a, meta) in loaded.items()
    }
    donors, ends = next_checkpoints(files)
    changed = 0
    for path, donor in donors.items():
        arrays, meta = loaded[path]
        states = [
            k[: -len("_kind")]
            for k, v in meta.items()
            if k.endswith("_kind") and v == "arrays"
        ]
        out = dict(arrays)
        for p in states:
            for name, a in loaded[donor][0].items():
                if (
                    name.startswith(f"{p}_s")
                    and name in out
                    and out[name].shape == a.shape
                ):
                    changed += int(not mx.array_equal(out[name], a).item())
                    out[name] = a
        mx.save_safetensors(path, out, metadata=meta)
    for path in ends:
        os.remove(path)
    return {"changed": changed, "deleted": len(ends), "files": len(paths)}


def stop(p, grace: float) -> None:
    """SIGINT so the server writes what it holds, SIGKILL after ``grace``."""
    os.killpg(p.pid, signal.SIGINT)
    with contextlib.suppress(Exception):
        p.wait(grace)
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(30)


def document(marker: str, seed: int, sentences: int) -> str:
    """Varied made-up text (seeded): an open-ended reply about it has real alternatives at most tokens."""
    rng = random.Random(seed)
    out = [marker]
    for i in range(sentences):
        words = [rng.choice(WORDS) for _ in range(rng.randrange(7, 15))]
        out.append(f"In chapter {i}, the {' '.join(words)}.")
    return " ".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(
        YUNSHU_DEBUG_ROUTES="1",
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_CONSOLE="0",
    )
    tok = prompt_len.load_tokenizer(a.model)

    def doc(marker: str, seed: int) -> str:
        return prompt_len.build_text(
            tok, document(marker, seed, a.ctx // 8), a.ctx - 64
        )

    big, other = doc("Archive alpha.", 11), doc("Archive omega.", 12)
    ask = " Continue this archive with an original story of at least 250 words."

    def user(text):
        return [{"role": "user", "content": text}]

    def follow(base: list, reply: str, question: str):
        return [*base, {"role": "assistant", "content": reply}, *user(question)]

    first = user(big + ask)
    sib_b = user(
        big + " Summarise the archive's themes in an essay of at least 250 words."
    )
    sib_c = user(
        big + " Write a letter from one of its chroniclers, at least 250 words."
    )
    other_first = user(other + ask)
    again = "Now retell it from a different narrator, at length."
    last = "Finally, write a reflective epilogue of at least 250 words."
    home = os.path.join(a.work, "home")
    result: dict = {"ctx": a.ctx, "failures": [], "phases": {}}

    def serve(env: dict, log: str):
        os.environ.update(env)
        return probe.serve(a.model, a.port, home, os.path.join(a.work, log))

    def run(name: str, env: dict, body, grace: float = 120) -> dict:
        r: dict = {}
        p = serve(env, f"{name}.log")
        try:
            with probe.heartbeat(f"spec67 {name}"):
                body(r)
                r["_counters"] = counters(a.port)
        finally:
            stop(p, grace)
        result["phases"][name] = r
        return r

    def cold_body(r):
        r["first"] = request(a.port, first)
        r["sib_b"] = request(a.port, sib_b)
        r["sib_c"] = request(a.port, sib_c)
        r["other"] = request(a.port, other_first)
        r["second"] = request(a.port, follow(other_first, r["other"]["text"], again))
        r["third"] = request(
            a.port,
            follow(
                follow(other_first, r["other"]["text"], again),
                r["second"]["text"],
                last,
            ),
        )

    os.makedirs(home, exist_ok=True)
    base = {"YUNSHU_APC_REFERENCE_MIN_GB": "0.05"}
    cold = run(
        "cold",
        {**base, "YUNSHU_APC_MEMORY_GB": "0", "YUNSHU_APC_DISK": "0"},
        cold_body,
        30,
    )
    second = follow(other_first, cold["other"]["text"], again)
    third = follow(second, cold["second"]["text"], last)
    prompts = {
        "first": first,
        "sib_b": sib_b,
        "sib_c": sib_c,
        "other": other_first,
        "second": second,
        "third": third,
    }

    def ordinary_body(r):
        for name, messages in prompts.items():
            request(a.port, messages)
            r[name] = request(a.port, messages)

    ordinary = run(
        "ordinary",
        {
            "YUNSHU_APC_REFERENCE_MIN_GB": "1000000",
            "YUNSHU_APC_MEMORY_GB": "16",
            "YUNSHU_APC_DISK": "0",
        },
        ordinary_body,
    )

    def warm_body(r):
        with cf.ThreadPoolExecutor(3) as ex:
            r["first"] = request(a.port, first)
            # two requests with one prefix while the first turn's write is in flight
            fb, fc = (
                ex.submit(request, a.port, sib_b),
                ex.submit(request, a.port, sib_c),
            )
            r["sib_b"], r["sib_c"] = fb.result(), fc.result()
            # the second turn at once: its tip's write is still pending when it is adopted
            r["other"] = request(a.port, other_first)
            r["second"] = request(a.port, second)
            r["cancelled"] = request(a.port, third, cancel_after=1.0)
            time.sleep(2)
            r["third"] = request(a.port, third)

    def restart_body(r):
        for name in ("first", "second", "third", "sib_b"):
            r[name] = request(a.port, prompts[name])

    for chunks in ("0", "1"):
        tag = "" if chunks == "0" else "_chunked"
        env = {
            **base,
            "YUNSHU_APC_MEMORY_GB": "16",
            "YUNSHU_APC_DISK": "1",
            "YUNSHU_APC_DISK_CHUNKS": chunks,
        }
        shutil.rmtree(home, ignore_errors=True)
        os.makedirs(home)
        run(f"warm{tag}", env, warm_body, 180)
        if chunks == "0":
            saved = os.path.join(a.work, "ssd-copy")
            shutil.rmtree(saved, ignore_errors=True)
            shutil.copytree(home, saved)
        run(f"restart{tag}", env, restart_body)
        if chunks == "0":
            shutil.rmtree(home)
            shutil.copytree(saved, home)
            result["control_files"] = swap_states(home)
            run("control", env, restart_body)

    drift = {n: compare(cold[n]["tokens"], ordinary[n]["tokens"]) for n in prompts}
    result["ordinary_drift"] = drift
    limit = max(LIMIT_FACTOR * max(d["mean_abs"] for d in drift.values()), LIMIT_FLOOR)
    result["limit"] = limit
    if any(d["status"] != "ok" for d in drift.values()):
        result["failures"].append(
            f"the ordinary restore itself is not comparable: {drift}"
        )
    for name, r in result["phases"].items():
        if not name.startswith(("warm", "restart")):
            continue
        for n, got in r.items():
            if n.startswith("_") or got.get("cancelled"):
                continue
            c = compare(cold[n]["tokens"], got["tokens"])
            r[n]["compare"] = c
            if flagged(c, limit):
                result["failures"].append(f"{name}.{n}: {c}")
        if name.startswith("warm"):
            missing = [k for k in PATHS if not r["_counters"].get(k)]
            if missing:
                result["failures"].append(f"{name}: paths not engaged: {missing}")
        elif not r["first"]["cached"]:
            result["failures"].append(f"{name}.first restored nothing from the SSD")
    seen = {}
    for n, got in result["phases"]["control"].items():
        if n.startswith("_"):
            continue
        c = compare(cold[n]["tokens"], got["tokens"])
        seen[n] = {**c, "cached": got["cached"], "flagged": flagged(c, limit)}
    result["control"] = seen
    if not result["control_files"]["changed"]:
        result["failures"].append("control: no recurrent state was swapped")
    missed = [n for n, v in seen.items() if not (v["cached"] and v["flagged"])]
    if missed:
        result["failures"].append(f"the control was not caught on: {missed}")
    print(
        json.dumps(
            {
                "failures": result["failures"],
                "limit": limit,
                "ordinary_drift": {k: v["mean_abs"] for k, v in drift.items()},
                "compare": {
                    f"{p}.{n}": v["compare"]["mean_abs"]
                    for p, r in result["phases"].items()
                    for n, v in r.items()
                    if not n.startswith("_") and "compare" in v
                },
                "control": {
                    k: (v["mean_abs"], v["matched"], v["cached"], v["flagged"])
                    for k, v in seen.items()
                },
                "control_files": result["control_files"],
            }
        ),
        flush=True,
    )
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
