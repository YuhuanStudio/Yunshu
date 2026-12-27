"""CPU-only damaged native-call scaling probe; bounded workers keep old parsers measurable."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

from tests.support.tool_scaling_cases import ALL_FAMILIES, scaling_format, scaling_wire

from yunshu_engine import tool_format as tf
from yunshu_engine.tool_call_streamer import ToolCallStreamer

TOOLS = [
    {
        "name": "weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        },
    }
]


def wire(family, pattern, size):
    fmt = scaling_format(family)
    text = scaling_wire(family)
    token = {
        "braces": "{",
        "quotes": '"',
        "native_quotes": fmt.span.values.delimiter
        if fmt.span.values and fmt.span.values.delimiter
        else '"',
        "markers": fmt.start or "{",
        "half_markers": (fmt.start or "{")[: max(1, len(fmt.start) // 2)],
        "arrays": "[",
    }[pattern]
    payload = (token * (size // len(token) + 1))[:size]
    for quoted in (
        '<|"|>SENTINEL<|"|>',
        "<escape>SENTINEL<escape>",
        '"SENTINEL"',
        "'SENTINEL'",
        "SENTINEL",
    ):
        if quoted in text:
            return text.replace(quoted, payload, 1)
    raise ValueError(family)


def measure(conn, family, pattern, size, mode, recover_text=False):
    fmt = scaling_format(family)
    text = wire(family, pattern, size)
    start = time.perf_counter()
    try:
        if mode == "whole":
            tf.parse_tool_output(text, (fmt,), TOOLS, record=False)
        else:
            stream = ToolCallStreamer(
                (fmt,),
                tools=TOOLS,
                incremental=mode == "incremental",
                recover_text=recover_text,
            )
            rng = random.Random(128)
            at = 0
            while at < len(text):
                step = rng.randint(1, 20)
                stream.process_token(text[at : at + step])
                at += step
            stream.flush()
        result = {"ms": round(1000 * (time.perf_counter() - start), 3)}
    except Exception as exc:
        result = {
            "error": type(exc).__name__,
            "ms": round(1000 * (time.perf_counter() - start), 3),
        }
    conn.send(result)
    conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--recover-text", action="store_true")
    parser.add_argument("--families", nargs="*", default=ALL_FAMILIES)
    parser.add_argument(
        "--patterns",
        nargs="*",
        default=[
            "braces",
            "quotes",
            "native_quotes",
            "markers",
            "half_markers",
            "arrays",
        ],
    )
    args = parser.parse_args()
    # Resolve upstream modules before forking, outside timed sections.
    for family in args.families:
        scaling_format(family)
    ctx = mp.get_context("fork")
    results = []
    for family in args.families:
        for pattern in args.patterns:
            for size in (24 * 1024, 96 * 1024, 400 * 1024):
                for mode in ("whole", "stream", "incremental"):
                    parent, child = ctx.Pipe(False)
                    proc = ctx.Process(
                        target=measure,
                        args=(child, family, pattern, size, mode, args.recover_text),
                    )
                    proc.start()
                    child.close()
                    proc.join(args.timeout)
                    if proc.is_alive():
                        proc.terminate()
                        proc.join()
                        result = {"timeout_ms": args.timeout * 1000}
                    else:
                        result = (
                            parent.recv()
                            if parent.poll()
                            else {"error": f"exit {proc.exitcode}"}
                        )
                    parent.close()
                    row = {
                        "family": family,
                        "pattern": pattern,
                        "size": size,
                        "mode": mode,
                        **result,
                    }
                    results.append(row)
                    args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(family, "done", flush=True)


if __name__ == "__main__":
    main()
