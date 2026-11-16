"""Real-model APC identity: restore == cold for a conversation restored after another one (SSD tier, new process),
and a checkpoint stored by a drafting server is refused (cached 0) by a server whose rows never draft.

Phases (each a fresh server process): 1 serve A then B on a home, wait for the write-behind, SIGKILL; 2 restart on that home, B
(must hit B's SSD checkpoint beyond the head); 3 restart with YUNSHU_VLM_DRAFT=off, B (another variant key: must miss);
4 fresh home, A then B (same prefill spans as phase 1, nothing restored from disk); 5 fresh home, B alone (prefill from token 0).
Gates: p2 and p4 equal p1's B bit for bit (same spans); p3 equals p5 bit for bit; p5 equals p1's B bit for bit on every family (a restore must
give the plain path's output; Flash-Next fails this until MA-FN-SPLIT is fixed: 0.15 max |dlogprob|, equal tokens, three runs). Run under gpuq; exits nonzero on a failure."""

import argparse
import json
import os
import signal
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apc_restart_probe as probe  # noqa: E402
import prompt_len  # noqa: E402


SYSTEM = None  # a system message shared by every request (a head checkpoint of a chosen length)


def ask(port, text):
    body = json.dumps(
        {
            "model": "m",
            "messages": ([{"role": "system", "content": SYSTEM}] if SYSTEM else [])
            + [{"role": "user", "content": text}],
            "max_tokens": 48,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 2,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.load(r)
    ch = j["choices"][0]
    lp = [
        (
            t["token"],
            t["logprob"],
            [(x["token"], x["logprob"]) for x in t.get("top_logprobs", [])],
        )
        for t in (ch.get("logprobs") or {}).get("content", [])
    ]
    return {
        "text": (ch["message"].get("content") or "")
        + (ch["message"].get("reasoning_content") or ""),
        "lp": lp,
        "cached": probe.cached_of(j),
    }


def wait_writes(home, within):
    """Write-behind: the SIGKILL must come after the writer finished its files (no temp file left, size stable)."""
    root = Path(home)
    t0, last, quiet = time.time(), -1, 0
    while time.time() - t0 < within:
        files = [p for p in root.rglob("exact_*") if p.is_file()]
        temp = [p for p in files if p.suffix != ".safetensors" or p.name.count(".") > 1]
        size = sum(p.stat().st_size for p in files)
        quiet = quiet + 1 if (size == last and not temp) else 0
        if (
            quiet >= 10
        ):  # 20 s of unchanged size: a busy shared disk finishes a 700 MB file late
            return
        last = size
        time.sleep(2)


def phase(model, work, home, name, env, prompts, port, drain=False):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    p = probe.serve(model, port, home, os.path.join(work, f"{name}.log"))
    try:
        out = [ask(port, t) for t in prompts]
        if (
            drain
        ):  # write-behind: the SIGKILL must come after the writer finished its files
            time.sleep(8)
            wait_writes(home, 120)
        return out
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(60)  # the port is free again only when the process is gone
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def lp_equal(x, y):
    return x["text"] == y["text"] and x["lp"] == y["lp"]


def dlp(x, y):
    return max(
        (abs(u[1] - v[1]) for u, v in zip(x["lp"], y["lp"], strict=False)), default=0.0
    )


def system_of(tok, target):
    """A system message whose rendered turn is exactly ``target`` tokens (the first user turn then starts there)."""

    def rendered(text):
        # the system turn alone has no user query on this template: render it with a dummy user turn, cut at the user marker
        full = tok.apply_chat_template(
            [{"role": "system", "content": text}, {"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=False,
        )
        return len(
            tok.encode(full[: full.index("<|im_start|>user")], add_special_tokens=False)
        )

    for words in range(1, target):
        for extra in range(4):
            text = " ".join(f"note{i}" for i in range(words)) + " a" * extra
            n = rendered(text)
            if n == target:
                return text
            if n > target:
                break
    raise SystemExit(f"cannot build a system message of exactly {target} tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18994)
    ap.add_argument("--ctx", type=int, default=12000)
    ap.add_argument(
        "--head-tokens",
        type=int,
        default=0,
        help="a shared system message whose turn is this many tokens (rounded up to a multiple of 64 by filler words): the head "
        "checkpoint then sits on the 64 grid (0: no system message, the template's own head)",
    )
    a = ap.parse_args()
    tok = prompt_len.load_tokenizer(a.model)
    if a.head_tokens:
        global SYSTEM
        SYSTEM = system_of(tok, a.head_tokens)
    pa = "conversation A " + probe.make_prompt(tok, a.ctx)
    pb = "conversation B " + probe.make_prompt(tok, a.ctx)[::-1]
    home, same, plain = (
        os.path.join(a.work, d) for d in ("home", "home_same_grid", "home_plain")
    )
    for d in (home, same, plain):
        os.makedirs(d, exist_ok=True)
    # p1: A then B on one home, B is the reference of everything that continues from B's own checkpoints
    p1 = phase(a.model, a.work, home, "p1", {}, [pa, pb], a.port, drain=True)
    p2 = phase(a.model, a.work, home, "p2", {}, [pb], a.port)[0]
    p3 = phase(a.model, a.work, home, "p3", {"YUNSHU_VLM_DRAFT": "off"}, [pb], a.port)[
        0
    ]
    # p4: the same A-then-B history on a fresh home: same prefill spans as p1 (head after A), nothing restored from disk
    p4 = phase(a.model, a.work, same, "p4", {}, [pa, pb], a.port)[1]
    # p5: B alone on a fresh home, a prefill from token 0 (the spans p3 has: another variant, nothing to restore)
    p5 = phase(a.model, a.work, plain, "p5", {"YUNSHU_VLM_DRAFT": "off"}, [pb], a.port)[
        0
    ]
    ref = p1[1]
    print(
        "cached p1.B",
        ref["cached"],
        "p2 (restart, same variant)",
        p2["cached"],
        "p3 (other variant)",
        p3["cached"],
        "p4 (A then B, fresh home)",
        p4["cached"],
        "p5 (B alone)",
        p5["cached"],
        "p6 (APC off)",
        p6["cached"],
        flush=True,
    )
    print(
        "max |dlogprob| p2-p1.B",
        dlp(p2, ref),
        "p4-p1.B",
        dlp(p4, ref),
        "p3-p5",
        dlp(p3, p5),
        "p5-p1.B (different spans)",
        dlp(p5, ref),
        flush=True,
    )
    bad = []
    if p2["cached"] <= ref["cached"]:
        bad.append(
            f"p2: no SSD hit beyond the head after restart (cached {p2['cached']}, p1.B {ref['cached']})"
        )
    if p3["cached"] != 0:
        bad.append(
            f"p3: a checkpoint of another variant was restored (cached {p3['cached']})"
        )
    # same prefill spans: bit identical on every family
    for n, r, want in (("p2", p2, "p1.B"), ("p4", p4, "p1.B")):
        if not lp_equal(r, ref):
            bad.append(
                f"{n}: differs from {want} (max |dlogprob| {dlp(r, ref):.4g}, text equal {r['text'] == ref['text']})"
            )
    if not lp_equal(p6, ref):
        bad.append(
            f"p6: the prefix-cache-off run differs from p1.B (max |dlogprob| {dlp(p6, ref):.4g}, text equal {p6['text'] == ref['text']})"
        )
    if not lp_equal(p3, p5):
        bad.append(
            f"p3: differs from the plain cold run (max |dlogprob| {dlp(p3, p5):.4g})"
        )
    # a plain prefill from token 0 against one resumed after a head or a checkpoint: a restore must give the plain path's output
    # (user rule). Strict on every family; Flash-Next fails it until MA-FN-SPLIT is fixed (max |dlogprob| 0.15, equal tokens).
    if not lp_equal(p5, ref):
        bad.append(
            f"p5: the plain cold run differs from p1.B (max |dlogprob| {dlp(p5, ref):.4g}, text equal {p5['text'] == ref['text']})"
        )
    print("VERDICT", "FAIL" if bad else "PASS", bad, flush=True)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
