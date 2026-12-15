"""Engine vs stock decode speed on one checkpoint, in one gpuq job.

(a) stock: mlx_vlm (mlx_lm for a text-only checkpoint) load + stream_generate, greedy, EOS suppressed, the same
    chat-templated ~1K-token prompt, 256 tokens, 1 warmup + 3 reps (a child process, so its memory is gone before
    the server starts).
(b) engine: a yunshu server on the checkpoint, the same prompt through /v1/chat/completions streaming with
    min_tokens = max_tokens = 256, temperature 0, 1 warmup + 3 reps; once with the defaults (spec on) and once with
    YUNSHU_DRAFT=off (spec off). The served-path log lines (layer, drafter, lockstep) are kept.
(c) JSON with ratios engine/stock (decode, TTFT) and a verdict per engine pass: SLOW if decode < 0.95x stock or
    TTFT > 1.10x stock. Fail closed: an incomplete stream, a wrong token count, a prompt-size mismatch or a missing
    metric is an error (exit 1; the JSON still records what was seen).

Each rep's prompt starts with its own number so neither side can reuse a cached prefix. Decode tok/s excludes the
first token: (n - 1) / (t_last - t_first). TTFT is request start to first token.

    gpuq submit --label speedstock-X --priority 4 --mem-gb N -- python scripts/research/speed_vs_stock.py MODEL --out OUT.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DECODE_FLOOR = 0.95
TTFT_CEIL = 1.10
N_TOKENS = 256
FREE_MIN_TOKENS = (
    200  # the unforced rows must still run this long to give a decode rate
)
REPS = 3
PROMPT_TOKENS_TOLERANCE = 0.05
LOG_KEEP = re.compile(
    r"Round driver|layer|lockstep|spec|draft|MTP|DFlash|DSpark|n-gram|ngram|packed|generic|dense|flashnext|plan blocks bound|bind self-check",
    re.IGNORECASE,
)

_PARAGRAPHS = (
    "The harbour town woke slowly. Fishing boats knocked against the quay while gulls argued over the "
    "morning's scraps, and the baker propped open her door to let the smell of warm rye drift down the cobbles. ",
    "Across the valley the railway followed the river, crossing it twice on iron bridges that rang when the "
    "freight trains passed. Farmers watched the sky, counted the days to harvest, and traded rumours about "
    "the price of grain in the capital. ",
    "In the library on the hill, a retired cartographer catalogued maps no one had asked for. Each sheet "
    "recorded a coastline that had since moved, a border that had since dissolved, or a village that the "
    "tide had taken back. ",
    "Winter arrived with a hard frost. The schoolteacher lit the stove early, the children stamped snow "
    "from their boots, and the lesson that day was about how rivers remember the mountains they come from. ",
)


NO_THINKING = False  # set from --no-thinking: the chat template runs with enable_thinking=false (the reply starts as the answer)
PROMPT_KIND = "prose"  # set from --prompt-kind; "code" is a copy-heavy file rewrite (high speculative acceptance)

_CODE_FN = (
    "def {name}(record, strict=False):\n"
    '    """Normalize one {name} record and return a dict ready for storage."""\n'
    "    fields = {{}}\n"
    "    for key, value in record.items():\n"
    "        if value is None:\n"
    "            continue\n"
    "        if isinstance(value, str):\n"
    "            value = value.strip().lower()\n"
    "        fields[key] = value\n"
    "    if strict and not fields:\n"
    "        raise ValueError('empty {name} record')\n"
    "    fields['count'] = len(fields)\n"
    "    return fields\n\n\n"
)
_CODE_NAMES = (
    "parse_user", "parse_order", "parse_invoice", "parse_ticket", "parse_device", "parse_event",
    "parse_session", "parse_message", "parse_account", "parse_product", "parse_review", "parse_shipment",
    "parse_payment", "parse_report", "parse_project", "parse_comment", "parse_asset", "parse_alert",
)  # fmt: skip


def make_code_prompt(rep: int, target_words: int = 380) -> list[dict]:
    """A ~1K-token Python file and the instruction to rewrite it in full with one change (a copy-heavy reply)."""
    body, i = [f"# build {rep:03d}\n\n"], 0
    while sum(len(p.split()) for p in body) < target_words:
        body.append(
            _CODE_FN.format(
                name=_CODE_NAMES[i % len(_CODE_NAMES)]
                + (f"_{i // len(_CODE_NAMES)}" if i >= len(_CODE_NAMES) else "")
            )
        )
        i += 1
    user = (
        "Here is a Python file.\n\n```python\n" + "".join(body) + "```\n\n"
        "Rewrite the whole file in full, changing only the first function so that it also removes keys that start "
        "with an underscore. Keep every other line exactly as it is."
    )
    return [{"role": "user", "content": user}]


def thinking_extras() -> dict:
    """Request fields that switch the template's thinking off (empty when the flag is not set)."""
    return {"chat_template_kwargs": {"enable_thinking": False}} if NO_THINKING else {}


def make_prompt(rep: int, target_words: int = 700) -> list[dict]:
    """Chat messages of about 1K tokens of plain prose plus a long-continuation instruction; ``rep`` goes first."""
    if PROMPT_KIND == "code":
        return make_code_prompt(rep)
    body, i = [], 0
    while sum(len(p.split()) for p in body) < target_words:
        body.append(_PARAGRAPHS[i % len(_PARAGRAPHS)])
        i += 1
    user = (
        f"Reference {rep:03d}. Read the passage below.\n\n{''.join(body)}\n\n"
        "Now continue the story in the same style. Write a long, detailed continuation of at least "
        "one thousand words, with new characters and events, and do not stop early."
    )
    return [{"role": "user", "content": user}]


def timing_from_events(t0: float, events: list[tuple[float, int]]) -> dict:
    """events: (monotonic time, cumulative generated tokens) per arrival. Decode excludes the first token."""
    if not events:
        raise ValueError("no token events")
    t_first, n_first = events[0]
    t_last, n_last = events[-1]
    if n_last < 2 or t_last <= t_first:
        raise ValueError(
            f"cannot time decode: {n_last} tokens in {t_last - t_first:.4f}s"
        )
    return {
        "ttft_s": t_first - t0,
        "decode_tps": (n_last - n_first) / (t_last - t_first),
        "tokens": n_last,
    }


def summarize(reps: list[dict]) -> dict:
    if len(reps) < REPS:
        raise ValueError(f"{len(reps)} reps, need {REPS}")
    for key in ("ttft_s", "decode_tps", "tokens", "prompt_tokens"):
        if any(r.get(key) is None for r in reps):
            raise ValueError(f"missing metric {key}")
    return {
        "decode_tps": statistics.median(r["decode_tps"] for r in reps),
        "ttft_s": statistics.median(r["ttft_s"] for r in reps),
        "decode_tps_all": [round(r["decode_tps"], 3) for r in reps],
        "ttft_s_all": [round(r["ttft_s"], 4) for r in reps],
        "prompt_tokens": reps[0]["prompt_tokens"],
        "tokens": [r["tokens"] for r in reps],
    }


def verdict(stock: dict, engine: dict) -> dict:
    d = engine["decode_tps"] / stock["decode_tps"]
    t = engine["ttft_s"] / stock["ttft_s"]
    slow = d < DECODE_FLOOR or t > TTFT_CEIL
    return {
        "decode_ratio": round(d, 4),
        "ttft_ratio": round(t, 4),
        "verdict": "SLOW" if slow else "OK",
    }


def check_prompt_match(stock_tokens: int, engine_tokens: int) -> None:
    if abs(stock_tokens - engine_tokens) > PROMPT_TOKENS_TOLERANCE * stock_tokens:
        raise ValueError(
            f"prompt size differs: stock {stock_tokens} vs engine {engine_tokens} tokens"
        )


# ---------------------------------------------------------------- stock child


def _is_vlm(model: str) -> bool:
    cfg = json.loads((Path(model) / "config.json").read_text())
    return any(
        k in cfg for k in ("vision_config", "audio_config")
    ) or "vision_config" in cfg.get("text_config", {})


def _ids(v) -> list[int]:
    if v is None:
        return []
    if isinstance(v, (int, float)):
        return [int(v)]
    return [int(x) for x in v]


def collect_eos(tok, model: str) -> list[int]:
    """Every stop id the tokenizer and the checkpoint's config / generation_config name (a scalar or a list)."""
    ids = _ids(getattr(tok, "eos_token_ids", None)) + _ids(
        getattr(tok, "eos_token_id", None)
    )
    inner = getattr(tok, "tokenizer", tok)
    for token in (
        getattr(inner, "eos_token", None),
        "<end_of_utterance>",
        "<|im_end|>",
        "<|eot_id|>",
        "<end_of_turn>",
    ):
        # the end-of-turn token a chat tokenizer ends a reply with (SmolVLM: <end_of_utterance>, not the config's eos id)
        try:
            tid = inner.convert_tokens_to_ids(token) if token else None
        except Exception:  # noqa: BLE001
            tid = None
        if (
            isinstance(tid, int)
            and tid >= 0
            and tid != getattr(inner, "unk_token_id", None)
        ):
            ids.append(tid)
    for name in ("config.json", "generation_config.json"):
        f = Path(model) / name
        if f.exists():
            cfg = json.loads(f.read_text())
            ids += _ids(cfg.get("eos_token_id"))
            ids += _ids(cfg.get("text_config", {}).get("eos_token_id"))
    return sorted(set(ids))


def stock_child(
    model: str, out: str, lib: str, dry: bool = False, mask_eos: bool = True
) -> None:
    import mlx.core as mx

    use_vlm = _is_vlm(model) if lib == "auto" else lib == "vlm"
    errors = []
    for attempt in [use_vlm, not use_vlm] if lib == "auto" else [use_vlm]:
        try:
            if attempt:
                from mlx_vlm import load
                from mlx_vlm.generate import stream_generate

                m, proc = load(model, lazy=dry)
                tok = getattr(proc, "tokenizer", proc)
                libname = "mlx_vlm"
            else:
                from mlx_lm import load
                from mlx_lm.generate import stream_generate

                m, tok = load(model, lazy=dry)
                proc = tok
                libname = "mlx_lm"
            break
        except Exception as exc:  # noqa: BLE001
            errors.append(
                f"{'mlx_vlm' if attempt else 'mlx_lm'}: {type(exc).__name__}: {exc}"
            )
    else:
        Path(out).write_text(
            json.dumps({"error": "stock load failed", "details": errors})
        )
        sys.exit(1)

    eos = collect_eos(tok, model)

    def no_eos(_tokens, logits):
        # Mask EOS and every other stop id: -inf on the stop columns.
        mask = mx.zeros(logits.shape[-1], dtype=logits.dtype)
        mask = mask.at[mx.array(eos)].add(-1e9) if eos else mask
        return logits + mask

    def build(rep: int):
        msgs = make_prompt(rep)
        kw = {"enable_thinking": False} if NO_THINKING else {}
        try:
            prompt = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **kw
            )
        except Exception:  # noqa: BLE001
            prompt = proc.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **kw
            )
        if libname == "mlx_lm":  # the template carries the specials already
            prompt = tok.encode(prompt, add_special_tokens=False)
        return prompt

    if dry:
        # No weights read (lazy load) and no generation: the load class, the template, the tokenizer, the stop-id mask.
        prompt = build(0)
        n_prompt = len(prompt) if isinstance(prompt, list) else len(tok.encode(prompt))
        probe = no_eos(None, mx.zeros((1, max([*eos, 1]) + 8)))
        mx.eval(probe)
        if eos and float(probe[0, eos[0]]) > -1e8:
            raise RuntimeError("stop-id mask did not apply")
        Path(out).write_text(
            json.dumps(
                {
                    "dry_run": "ok",
                    "lib": libname,
                    "prompt_tokens": n_prompt,
                    "eos": eos,
                    "load_errors": errors,
                }
            )
        )
        return

    def one(rep: int) -> dict:
        prompt = build(rep)
        events, prompt_tokens = [], None
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        last_n = 0
        kwargs = dict(max_tokens=N_TOKENS)
        if mask_eos:  # the stop-id mask is a logits processor; --no-stock-mask times stock without it
            kwargs["logits_processors"] = [no_eos]
        if libname == "mlx_vlm":
            kwargs["temperature"] = 0.0
        text_parts: list[str] = []
        for r in stream_generate(m, proc, prompt, **kwargs):
            text_parts.append(r.text or "")
            prompt_tokens = r.prompt_tokens
            n = r.generation_tokens
            if n > last_n:
                events.append((time.perf_counter(), n))
                last_n = n
        t = timing_from_events(t0, events)
        t["prompt_tokens"] = prompt_tokens
        t["sample_text"] = "".join(text_parts)[:200]
        t["peak_gb"] = mx.get_peak_memory() / 1e9
        if t["tokens"] != N_TOKENS:
            raise RuntimeError(
                f"stock rep {rep}: {t['tokens']} tokens, expected {N_TOKENS}"
            )
        return t

    one(0)
    reps = [one(i) for i in range(1, REPS + 1)]
    res = summarize(reps)
    res.update(
        lib=libname,
        peak_gb=max(r["peak_gb"] for r in reps),
        load_errors=errors,
        sample_text=reps[-1]["sample_text"],
    )
    Path(out).write_text(json.dumps(res))


# ---------------------------------------------------------------- engine pass


def _post_stream(url: str, body: dict, timeout: float = 600) -> dict:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    events, usage, finish, pieces, sample = [], None, None, 0, []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            if len(sample) < 8:
                sample.append(data[:240])
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(f"stream error: {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                d = ch.get("delta") or {}
                if any(v for k, v in d.items() if k != "role"):
                    pieces += 1
                    events.append((time.perf_counter(), pieces))
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    return {
        "t0": t0,
        "events": events,
        "usage": usage,
        "finish": finish,
        "sample": sample,
    }


def parse_engine_rep(r: dict, free: bool = False) -> dict:
    """Decode time comes from the chunk arrival times; the token count and prompt size from the usage block."""
    if r["finish"] is None:
        raise RuntimeError("stream ended without a finish_reason (incomplete)")
    u = r["usage"]
    if not u or not u.get("completion_tokens") or not u.get("prompt_tokens"):
        raise RuntimeError(f"stream carried no usage block: {u}")
    want = FREE_MIN_TOKENS if free else N_TOKENS
    if (u["completion_tokens"] < want) if free else (u["completion_tokens"] != want):
        raise RuntimeError(
            f"engine produced {u['completion_tokens']} tokens, expected {want}"
            f"{'+' if free else ''}"
        )
    ev = r["events"]
    if len(ev) < 2:
        raise RuntimeError(
            f"fewer than 2 streamed chunks; first lines: {r.get('sample')}"
        )
    # A chunk may carry several tokens; scale chunk counts to the usage total so the rate is per token.
    t_first, t_last = ev[0][0], ev[-1][0]
    n_chunks = len(ev)
    tokens_after_first = u["completion_tokens"] * (n_chunks - 1) / n_chunks
    if t_last <= t_first:
        raise RuntimeError("no time between first and last chunk")
    return {
        "ttft_s": t_first - r["t0"],
        "decode_tps": tokens_after_first / (t_last - t_first),
        "tokens": u["completion_tokens"],
        "prompt_tokens": u["prompt_tokens"],
        "chunks": n_chunks,
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
    }


ROUND_RE = re.compile(
    r"round driver idle: (\d+) decode steps \((\d+) pipelined\), ([\d.]+) ms in a step"
)


def round_stats(text: str) -> list[dict]:
    """Per finished request of 100+ steps, in order: decode steps (rounds when speculating), tokens per round, ms in a step."""
    out = []
    for m in ROUND_RE.finditer(text):
        n = int(m.group(1))
        if n >= 60:
            out.append(
                {
                    "steps": n,
                    "tokens_per_step": round((N_TOKENS - 1) / n, 3),
                    "ms_in_step": float(m.group(3)),
                }
            )
    return out


def probe_request(url: str) -> dict:
    """One short non-streaming request: what the reply carries (content, reasoning, finish, usage), kept in the JSON so an
    empty stream can be told from a reasoning-only or special-token-only reply."""
    body = {
        "model": "default",
        "messages": make_prompt(98),
        "max_tokens": 48,
        "temperature": 0,
        **thinking_extras(),
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        obj = json.loads(resp.read())
    ch = (obj.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return {
        "content": (msg.get("content") or "")[:200],
        "reasoning_content": (msg.get("reasoning_content") or "")[:200],
        "finish_reason": ch.get("finish_reason"),
        "usage": obj.get("usage"),
    }


def apc_repeat(url: str) -> dict:
    """The same prompt twice: the second request's cached prefix tokens (usage) show the prefix cache engaging."""
    body = {
        "model": "default",
        "messages": make_prompt(99),
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": 8,
        **thinking_extras(),
    }
    first = _post_stream(url, body)
    second = _post_stream(url, body)
    out = {}
    for name, r in (("first", first), ("second", second)):
        u = r["usage"] or {}
        det = u.get("prompt_tokens_details") or {}
        out[name] = {
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": det.get("cached_tokens", u.get("cached_tokens")),
            "ttft_s": (r["events"][0][0] - r["t0"]) if r["events"] else None,
        }
    return out


def _rss_gb(pid: int) -> float:
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return int(out) / 1048576 if out else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def engine_pass(
    model: str,
    port: int,
    tag: str,
    extra_env: dict,
    out_dir: Path,
    tree: str,
    out_stem: str,
) -> dict:
    env = dict(
        os.environ,
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
        **extra_env,
    )
    log_path = out_dir / f"{out_stem}_{tag}.log"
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
            "--no-console",
        ],
        cwd=tree,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(1800):
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2)
                ready = True
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"{tag}: server exited rc={proc.returncode}: {log_path.read_text()[-600:]}"
                    ) from None
                time.sleep(1)
        if not ready:
            raise RuntimeError(f"{tag}: server not ready")
        peak_rss = 0.0
        engine_pass.last_probe = probe_request(url)

        def one(rep: int, free: bool = False) -> dict:
            nonlocal peak_rss
            body = {
                "model": "default",
                "messages": make_prompt(rep + 20 if free else rep),
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0,
                "max_tokens": N_TOKENS,
                **thinking_extras(),
            }
            if not free:  # unforced rows skip min_tokens: it puts the row on a logits processor, off the pipelined step
                body["min_tokens"] = N_TOKENS
            res = parse_engine_rep(_post_stream(url, body), free=free)
            peak_rss = max(peak_rss, _rss_gb(proc.pid))
            return res

        res: dict = {}
        try:
            one(0)
            res = summarize([one(i) for i in range(1, REPS + 1)])
        except Exception as exc:  # noqa: BLE001
            res["forced_error"] = f"{type(exc).__name__}: {exc}"
        try:
            one(0, True)
            res["free"] = summarize([one(i, True) for i in range(1, REPS + 1)])
        except Exception as exc:  # noqa: BLE001
            res["free_error"] = f"{type(exc).__name__}: {exc}"
        if (
            "forced_error" in res and "free_error" in res
        ):  # nothing measured: fail closed
            raise RuntimeError(
                f"{tag}: {res['forced_error']} | {res['free_error']} | probe: {engine_pass.last_probe}"
            )
        res["peak_rss_gb"] = peak_rss
        res["apc_repeat"] = apc_repeat(url)
        res["env"] = extra_env
        res["probe"] = engine_pass.last_probe
        return res
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, 9)
        proc.wait(30)
        log.close()
        lines = [
            ln.strip()
            for ln in log_path.read_text(errors="replace").splitlines()
            if LOG_KEEP.search(ln)
        ]
        engine_pass.last_lines = lines[:60]
        engine_pass.rounds = round_stats(log_path.read_text(errors="replace"))
        engine_pass.log_path = str(log_path)


engine_pass.last_lines = []
engine_pass.last_probe = None
engine_pass.rounds = []


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18990)
    ap.add_argument("--stock-lib", choices=("auto", "vlm", "lm"), default="auto")
    ap.add_argument("--spec-off", choices=("always", "never"), default="always")
    ap.add_argument(
        "--stock-fallback",
        help="checkpoint the stock arm loads when stock cannot load the served one (noted in the JSON)",
    )
    ap.add_argument(
        "--dry-run-stock",
        action="store_true",
        help="load the stock arm lazily and run template / tokenizer / stop-id mask only (no weights, no generation)",
    )
    ap.add_argument(
        "--tree",
        help="repo checkout whose python/ the engine server runs (default: this script's checkout)",
    )
    ap.add_argument(
        "--engine-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra environment for the spec-on engine pass (e.g. YUNSHU_DRAFT=/path/to/drafter); recorded in the JSON",
    )
    ap.add_argument(
        "--no-thinking",
        action="store_true",
        help="enable_thinking=false in the template (stock) and chat_template_kwargs (engine): the reply starts as the answer",
    )
    ap.add_argument(
        "--no-stock-mask",
        action="store_true",
        help="the stock arm runs without the stop-id logits processor (it must still reach 256 tokens): sizes the processor's cost",
    )
    ap.add_argument("--prompt-kind", choices=("prose", "code"), default="prose")
    ap.add_argument("--stock-child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    global PROMPT_KIND, NO_THINKING
    PROMPT_KIND = a.prompt_kind
    NO_THINKING = a.no_thinking
    if a.stock_child:
        stock_child(
            a.model, a.stock_child, a.stock_lib, a.dry_run_stock, not a.no_stock_mask
        )
        return 0
    if not 18990 <= a.port <= 18998:
        print("port must be 18990-18998", file=sys.stderr)
        return 2

    if not (Path(a.model) / "config.json").is_file():
        print(f"no config.json under {a.model}", file=sys.stderr)
        return 2
    if a.dry_run_stock:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(
            [
                sys.executable,
                __file__,
                a.model,
                "--out",
                a.out,
                "--stock-child",
                a.out,
                "--stock-lib",
                a.stock_lib,
                "--dry-run-stock",
            ]
        ).returncode
        print(Path(a.out).read_text() if Path(a.out).exists() else f"no output rc={rc}")
        return rc
    tree = str(Path(a.tree or Path(__file__).resolve().parents[2]).resolve())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "model": a.model,
        "n_tokens": N_TOKENS,
        "reps": REPS,
        "prompt_kind": a.prompt_kind,
        "no_thinking": a.no_thinking,
        "stock_mask": not a.no_stock_mask,
        "engine_tree": tree,
        "engine_tree_head": subprocess.run(
            ["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "error": None,
    }

    def finish(rc: int) -> int:
        out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return rc

    try:
        stock_path = out.with_suffix(".stock.json")
        stock_path.unlink(missing_ok=True)

        def run_stock(path: str) -> int:
            stock_path.unlink(missing_ok=True)
            return subprocess.run(
                [
                    sys.executable,
                    __file__,
                    path,
                    "--out",
                    str(out),
                    "--stock-child",
                    str(stock_path),
                    "--stock-lib",
                    a.stock_lib,
                    "--prompt-kind",
                    a.prompt_kind,
                    *(["--no-thinking"] if a.no_thinking else []),
                    *(["--no-stock-mask"] if a.no_stock_mask else []),
                ]
            ).returncode

        rc = run_stock(a.model)
        result["stock_model"] = a.model
        if (rc != 0 or not stock_path.exists()) and a.stock_fallback:
            result["stock_primary_failure"] = (
                json.loads(stock_path.read_text())
                if stock_path.exists()
                else f"rc={rc}"
            )
            rc = run_stock(a.stock_fallback)
            result["stock_model"] = a.stock_fallback
        if rc != 0 or not stock_path.exists():
            result["stock"] = (
                json.loads(stock_path.read_text()) if stock_path.exists() else None
            )
            raise RuntimeError(f"stock child failed rc={rc}")
        result["stock"] = json.loads(stock_path.read_text())

        passes = [("spec_on", dict(kv.split("=", 1) for kv in a.engine_env))]
        if a.spec_off == "always":
            passes.append(("spec_off", {"YUNSHU_DRAFT": "off"}))
        for tag, env in passes:
            res = engine_pass(a.model, a.port, tag, env, out.parent, tree, out.stem)
            res["served_log"] = engine_pass.last_lines
            res["full_log"] = engine_pass.log_path
            res["rounds"] = engine_pass.rounds
            result[f"engine_{tag}"] = res
            check_prompt_match(
                result["stock"]["prompt_tokens"],
                res.get("prompt_tokens") or res["free"]["prompt_tokens"],
            )
            if "forced_error" not in res:
                result[f"verdict_{tag}"] = verdict(result["stock"], res)
        for tag in [t for t, _ in passes]:
            free = result[f"engine_{tag}"].get("free")
            if free:
                result[f"verdict_{tag}_free"] = verdict(result["stock"], free)
        # the unforced rows are what a user gets; the forced ones stay when a model cannot run unforced
        ver = [
            (result.get(f"verdict_{t}_free") or result[f"verdict_{t}"])["verdict"]
            for t, _ in passes
        ]
        result["verdict"] = "SLOW" if "SLOW" in ver else "OK"
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        return finish(1)
    return finish(0)


if __name__ == "__main__":
    sys.exit(main())
