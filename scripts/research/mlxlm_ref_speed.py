"""Reference single-stream speed of STOCK mlx-lm on a checkpoint (no Yunshu code on the path).

Each row: a prompt of exactly N token ids (repeated fixed text, cut to N), then
mlx_lm.stream_generate with greedy sampling and max_tokens=128. Rows are rewritten to
the JSON file after every row. The first row failing aborts the run with exit code 1.

The pure helpers (fit_prompt_ids, reps_for, build_row) import nothing from mlx.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_LENGTHS = (1024, 8192, 32768, 131072)
DEFAULT_REPS = 3
ONE_REP_FROM = 131072
DECODE_TOKENS = 128
SAMPLE_TOKENS = 60
BASE_TEXT = (
    "The quick brown fox jumps over the lazy dog while the engineer measures "
    "throughput, latency and memory on a quiet machine. Each sentence adds a little "
    "more context so that the prompt grows in a predictable way. "
)


def fit_prompt_ids(base_ids: list[int], n: int) -> list[int]:
    """Return exactly n token ids by repeating base_ids and cutting to n."""
    if n <= 0:
        raise ValueError("prompt length must be positive")
    if not base_ids:
        raise ValueError("base token ids are empty")
    reps = -(-n // len(base_ids))
    return (base_ids * reps)[:n]


def reps_for(length: int, default: int = DEFAULT_REPS) -> int:
    """131072 tokens is measured once; every other length gets the default count."""
    return 1 if length >= ONE_REP_FROM else default


def build_row(
    *,
    length: int,
    rep: int,
    prompt_tokens: int,
    prompt_tps: float,
    generation_tokens: int,
    generation_tps: float,
    peak_memory_gb: float,
    response_peak_memory_gb: float,
    sample_text: str,
) -> dict[str, Any]:
    """One result row with stable field names and rounded numbers."""
    return {
        "length": length,
        "rep": rep,
        "prompt_tokens": prompt_tokens,
        "prompt_tps": round(float(prompt_tps), 2),
        "generation_tokens": generation_tokens,
        "generation_tps": round(float(generation_tps), 2),
        "peak_memory_gb": round(float(peak_memory_gb), 3),
        "response_peak_memory_gb": round(float(response_peak_memory_gb), 3),
        "sample_text": sample_text,
    }


def _write(out: Path, payload: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    return {"mlx": version("mlx"), "mlx_lm": version("mlx-lm")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model", required=True, help="model directory (symlinked checkpoint)"
    )
    ap.add_argument("--out", required=True, help="JSON result path")
    ap.add_argument("--lengths", default=",".join(map(str, DEFAULT_LENGTHS)))
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS)
    ap.add_argument("--max-tokens", type=int, default=DECODE_TOKENS)
    ap.add_argument("--sample-tokens", type=int, default=SAMPLE_TOKENS)
    args = ap.parse_args(argv)

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    out = Path(args.out)
    payload: dict[str, Any] = {
        "model_dir": str(Path(args.model).resolve()),
        "versions": _versions(),
        "decode_tokens": args.max_tokens,
        "sampler": "greedy (temp=0)",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rows": [],
    }
    print(f"loading {args.model}", flush=True)
    model, tokenizer = load(args.model)
    base_ids = tokenizer.encode(BASE_TEXT * 4000)
    sampler = make_sampler(temp=0.0)

    for length in lengths:
        for rep in range(1, reps_for(length, args.reps) + 1):
            ids = fit_prompt_ids(base_ids, length)
            mx.reset_peak_memory()
            try:
                last = None
                gen_ids: list[int] = []
                for resp in stream_generate(
                    model, tokenizer, ids, max_tokens=args.max_tokens, sampler=sampler
                ):
                    last = resp
                    if len(gen_ids) < args.sample_tokens:
                        gen_ids.append(resp.token)
                if last is None:
                    raise RuntimeError("stream_generate yielded no response")
                peak = mx.get_peak_memory() / 2**30
                row = build_row(
                    length=length,
                    rep=rep,
                    prompt_tokens=last.prompt_tokens,
                    prompt_tps=last.prompt_tps,
                    generation_tokens=last.generation_tokens,
                    generation_tps=last.generation_tps,
                    peak_memory_gb=peak,
                    response_peak_memory_gb=last.peak_memory,
                    sample_text=tokenizer.decode(gen_ids[: args.sample_tokens]),
                )
            except Exception as exc:  # noqa: BLE001 - record and stop on any failure
                payload.setdefault("errors", []).append(
                    {"length": length, "rep": rep, "message": repr(exc)}
                )
                _write(out, payload)
                print(
                    f"FAILED length={length} rep={rep}: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
                if not payload["rows"]:
                    return 1  # the first row failing stops the run at once
                continue
            payload["rows"].append(row)
            _write(out, payload)
            print(
                f"len={length} rep={rep} prompt_tokens={row['prompt_tokens']} "
                f"prompt_tps={row['prompt_tps']} decode_tps={row['generation_tps']} "
                f"peak_gb={row['peak_memory_gb']}",
                flush=True,
            )
            if length == lengths[0] and rep == 1:
                print("first 60 generated tokens:\n" + row["sample_text"], flush=True)

    payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write(out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
