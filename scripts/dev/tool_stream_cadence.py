"""CPU-only deterministic argument cadence probe; no model or server requests."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from tests.unit.test_cut_tool_calls import TOOLS, _format
from tests.unit.test_partial_tool_args import STREAMS

from yunshu_engine.tool_call_streamer import ToolCallStreamer


def measure(name, size):
    fmt, case = _format(name)
    value = ("ordinary file contents " * (size // 22 + 1))[:size]
    text = case.head + case.block("Read", {"path": value}) + case.tail
    options = (
        {"recover_text": True}
        if "recover_text" in inspect.signature(ToolCallStreamer).parameters
        else {}
    )
    stream = ToolCallStreamer((fmt,), tools=TOOLS, incremental=True, **options)
    updates = []
    for token, at in enumerate(range(0, len(text), 4)):
        if any(e.tool_call_args_delta for e in stream.process_token(text[at : at + 4])):
            updates.append(token)
    if any(e.tool_call_args_delta for e in stream.flush()):
        updates.append(token + 1)
    data_end = text.index(value) + len(value)
    body_updates = [t for t in updates if t * 4 < data_end]
    return {
        "family": name,
        "size": size,
        "pieces": len(updates),
        "max_token_gap": max(
            (b - a for a, b in zip(updates, updates[1:], strict=False)), default=0
        ),
        "max_body_token_gap": max(
            (b - a for a, b in zip(body_updates, body_updates[1:], strict=False)),
            default=0,
        ),
        "native_closing_tokens": (len(text) - data_end + 3) // 4,
        "first_piece_token": updates[0] if updates else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        measure(name, size)
        for name in STREAMS
        for size in (2 * 1024, 20 * 1024, 100 * 1024)
    ]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
