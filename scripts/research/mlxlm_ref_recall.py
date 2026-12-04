"""Long-context RECALL of STOCK mlx-lm on the same prompts as Yunshu's long ladder (no Yunshu engine on the path).

For each rung (total prompt tokens), the user message is the one long_ladder builds: ``[session <nonce>] `` + facts(n) +
question(shelf), with n chosen so the rendered prompt counts within 1% of the rung (HF fast tokenizer of the checkpoint).
The rendered chat text comes from the official Qwen4 renderer (``yunshu_engine.arch.qwen4.qwen4_chat.render``, enable_thinking
false, generation prompt on). The ids go to ``mlx_lm.stream_generate`` with greedy sampling and max_tokens=24. The answer is
right when the first integer in the reply is shelf * 7 + 3.

The JSON file is rewritten after every rung. The first rung failing to run exits 1 at once; a later rung's failure (for
example a memory refusal at 262144) is recorded as the row's ``error`` and the run continues.

The pure helpers (facts, question, user_message, size_for_rung, first_int, verdict_row) import nothing from mlx.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULT_RUNGS = (65536, 131072, 262144)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

DEFAULT_MODEL = str(host.BUILD_ROOT / "mlxlm-q4/model")
DEFAULT_OUT = str(host.BUILD_ROOT / "mlxlm-q4/recall-stock.json")
MAX_TOKENS = 24
TOLERANCE = 0.01
TOKENS_PER_FACT_BUDGET = 16  # starting guess for n, the token count corrects it
SIZING_PASSES = 12
NONCE = "mlxlm-ref-recall"
GIB = 1 << 30


# Copied verbatim from python/yunshu_verify/executors/identity.py::facts and long_ladder.py::question (importing the
# executors package pulls the verify runner, which this reference script does not need).
def facts(n: int) -> str:
    return "Reference notes. " + " ".join(
        f"Fact {i}: the archive shelf {i} holds ledger volume {i * 7 + 3}."
        for i in range(1, n + 1)
    )


def question(shelf: int) -> str:
    return (
        f"\nQuestion: which ledger volume is on shelf {shelf}? Reply with the number alone on the first line, "
        "then count from 1 to 80, one number per line."
    )


def shelf_for(n: int) -> int:
    """The asked shelf sits two thirds of the way down the notes (long_ladder.size_prompt)."""
    return max(1, 2 * n // 3)


def expected_volume(shelf: int) -> int:
    return shelf * 7 + 3


def user_message(n: int, nonce: str = NONCE) -> tuple[str, int]:
    """(message, shelf) of a ladder prompt with n facts."""
    shelf = shelf_for(n)
    return f"[session {nonce}] " + facts(n) + question(shelf), shelf


def within(tokens: int, rung: int, tolerance: float = TOLERANCE) -> bool:
    return abs(tokens - rung) <= tolerance * rung


def size_for_rung(
    count: Callable[[str], int], rung: int, nonce: str = NONCE
) -> dict[str, Any]:
    """Choose n so ``count`` of the rendered message is within 1% of ``rung``. ``count`` maps a user message to tokens."""
    n = max(50, rung // TOKENS_PER_FACT_BUDGET)
    tokens = 0
    msg, shelf = user_message(n, nonce)
    for _ in range(SIZING_PASSES):
        msg, shelf = user_message(n, nonce)
        tokens = count(msg)
        if within(tokens, rung):
            break
        n = max(50, round(n * rung / max(tokens, 1)))
    return {
        "rung": rung,
        "facts": n,
        "shelf": shelf,
        "expected": expected_volume(shelf),
        "message": msg,
        "prompt_tokens_planned": tokens,
        "within_1pct": within(tokens, rung),
    }


_INT = re.compile(r"\d+")


def first_int(text: str) -> int | None:
    m = _INT.search(text)
    return int(m.group(0)) if m else None


def verdict_row(
    *,
    rung: int,
    expected: int,
    text: str | None,
    prompt_tokens: int | None,
    prompt_tps: float | None,
    peak_gib: float | None,
    error: str | None = None,
) -> dict[str, Any]:
    got = first_int(text) if text is not None else None
    return {
        "rung": rung,
        "prompt_tokens": prompt_tokens,
        "expected": expected,
        "answer_text": text,
        "first_int": got,
        "right": error is None and got == expected,
        "peak_gib": None if peak_gib is None else round(float(peak_gib), 3),
        "prompt_tps": None if prompt_tps is None else round(float(prompt_tps), 2),
        "error": error,
    }


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    return {
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "transformers": version("transformers"),
    }


def _write(out: Path, payload: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--rungs", default=",".join(map(str, DEFAULT_RUNGS)))
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = ap.parse_args(argv)

    rungs = [int(x) for x in args.rungs.split(",") if x.strip()]
    out = Path(args.out)
    payload: dict[str, Any] = {
        "model_dir": str(Path(args.model).resolve()),
        "versions": {},
        "max_tokens": args.max_tokens,
        "sampler": "greedy (temp=0)",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rows": [],
        "errors": [],
    }

    # Everything CPU-side first (tokenizer and chat renderer), so a bad rung fails before the model loads.
    from transformers import AutoTokenizer

    from yunshu_engine.arch.qwen4.qwen4_chat import render

    hf = AutoTokenizer.from_pretrained(args.model)

    def rendered_count(msg: str) -> int:
        text = render(
            [{"role": "user", "content": msg}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return len(hf.encode(text, add_special_tokens=False))

    plans: list[tuple[dict[str, Any], list[int]]] = []
    for rung in rungs:
        plan = size_for_rung(rendered_count, rung)
        text = render(
            [{"role": "user", "content": plan["message"]}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = hf.encode(text, add_special_tokens=False)
        plan["prompt_tokens"] = len(ids)
        plan["within_1pct"] = within(len(ids), rung)
        del plan["message"]
        plans.append((plan, ids))
        print(
            f"rung={rung} facts={plan['facts']} shelf={plan['shelf']} expected={plan['expected']} "
            f"prompt_tokens={len(ids)} within_1pct={plan['within_1pct']}",
            flush=True,
        )
    payload["plans"] = [p for p, _ in plans]
    _write(out, payload)

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    payload["versions"] = _versions()
    print(f"loading {args.model}", flush=True)
    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=0.0)

    for plan, ids in plans:
        rung = plan["rung"]
        mx.reset_peak_memory()
        try:
            text_parts: list[str] = []
            last = None
            for resp in stream_generate(
                model, tokenizer, ids, max_tokens=args.max_tokens, sampler=sampler
            ):
                last = resp
                text_parts.append(resp.text)
            if last is None:
                raise RuntimeError("stream_generate yielded no response")
            row = verdict_row(
                rung=rung,
                expected=plan["expected"],
                text="".join(text_parts),
                prompt_tokens=last.prompt_tokens,
                prompt_tps=last.prompt_tps,
                peak_gib=mx.get_peak_memory() / GIB,
            )
        except Exception as exc:  # noqa: BLE001 - record the rung and go on (first rung: stop below)
            row = verdict_row(
                rung=rung,
                expected=plan["expected"],
                text=None,
                prompt_tokens=len(ids),
                prompt_tps=None,
                peak_gib=mx.get_peak_memory() / GIB,
                error=repr(exc),
            )
            print(f"FAILED rung={rung}: {exc!r}", file=sys.stderr, flush=True)
            payload["rows"].append(row)
            payload["errors"].append({"rung": rung, "message": repr(exc)})
            _write(out, payload)
            if len(payload["rows"]) == 1:
                return 1
            continue
        payload["rows"].append(row)
        _write(out, payload)
        print(
            f"rung={rung} prompt_tokens={row['prompt_tokens']} expected={row['expected']} "
            f"first_int={row['first_int']} right={row['right']} peak_gib={row['peak_gib']} "
            f"prompt_tps={row['prompt_tps']}\nanswer: {row['answer_text']!r}",
            flush=True,
        )

    payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write(out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
