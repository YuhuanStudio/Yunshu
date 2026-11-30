"""A streamed Inkling reply cut by max_tokens in the middle of its reasoning: is the reasoning text delivered?

    inkling2_stream_cut.py --model DIR --out F [--max-tokens 64]          (gpuq only)

Streams one chat completion (default effort) and prints every SSE event's delta fields and the final usage. Exit 1 when the stream
carries no reasoning_content and no content although completion tokens were generated."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))


def main() -> int:
    from m3sweep_jobs import routes_make_ctx, start_server, write

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    srv = start_server(a.model, "inkling-cut", ["YUNSHU_APC_DISK=0"], timeout=900)
    rows = []
    reasoning = content = ""
    usage = finish = None
    try:
        c = routes_make_ctx(srv, "", "vlm")
        for ev in c.oa.chat.completions.create(
            model=c.model,
            messages=[
                {
                    "role": "user",
                    "content": "Explain in detail why the sky is blue, with the physics of Rayleigh scattering.",
                }
            ],
            max_tokens=a.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        ):
            usage = ev.usage or usage
            for ch in ev.choices:
                d = ch.delta
                r = getattr(d, "reasoning_content", None) or (d.model_extra or {}).get(
                    "reasoning_content"
                )
                reasoning += r or ""
                content += d.content or ""
                finish = ch.finish_reason or finish
            rows.append(
                {
                    "content": ev.choices[0].delta.content if ev.choices else None,
                    "finish": finish,
                }
            )
    finally:
        srv.kill()
    out = {
        "events": len(rows),
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "finish": finish,
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_head": reasoning[:100],
    }
    print("RESULT", json.dumps(out), flush=True)
    write(a.out, out)
    return (
        1 if not (reasoning or content) and (out["completion_tokens"] or 0) > 0 else 0
    )


if __name__ == "__main__":
    sys.exit(main())
