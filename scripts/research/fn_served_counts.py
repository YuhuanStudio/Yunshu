"""What does a served Flash-Next request run inside which scope? (research, in-process through the real engine).

Loads the checkpoint with ``VLMEngine`` (the round driver serves the request), wraps - without changing behaviour - the
fixed-tile NAX projection, the chunked GDN recurrence, the decode GDN step kernel and the driver's prompt spans, and counts
every call by scope (prefill / tail / none = decode, verify, anything else). Prints the span plan the driver used, the
counts and the generated text.

usage: fn_served_counts.py --model <dir> [--text-file F] [--tokens 3000] [--max-tokens 32]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]

COUNTS: Counter = Counter()
SPANS: list[int] = []


def scope() -> str:
    from yunshu_engine.kernels import gdn_prefill

    if gdn_prefill._PREFILL.get():
        return "prefill"
    if gdn_prefill._TAIL.get():
        return "tail"
    return "other"


def wrap(owner, name: str, label: str) -> None:
    original = getattr(owner, name)

    def call(*a, **k):
        COUNTS[(label, scope())] += 1
        return original(*a, **k)

    setattr(owner, name, call)


async def main_async(a) -> None:
    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.kernels import gdn_prefill, nax_raw
    from yunshu_engine.vlm_engine import VLMEngine

    settings.set_override("YUNSHU_VLM_APC_MEMORY_GB", 1.0)
    original_prefill = flashnext.prefill

    def prefill(language_model, seg, *args, **kwargs):
        SPANS.append(int(seg.tokens.shape[0]))
        return original_prefill(language_model, seg, *args, **kwargs)

    flashnext.prefill = prefill
    raw_call = nax_raw.NaxRawLinear.__call__

    def raw(self, x):
        COUNTS[("nax_raw", scope())] += 1
        return raw_call(self, x)

    nax_raw.NaxRawLinear.__call__ = raw
    wrap(gdn_prefill, "chunked_padded", "gdn_chunked_padded")
    engine = VLMEngine(a.model)
    await engine.start()
    # the engine's own start installed the hooks: patch the installed GDN kernel entry after it exists
    from mlx_vlm.models.qwen3_5 import gated_delta as gd

    wrap(gd, "gated_delta_kernel", "gdn_kernel_entry")
    text = (
        Path(a.text_file).read_text()[: a.tokens * 4]
        if a.text_file
        else "The history of computing begins long before electronic machines. "
        * (a.tokens // 12)
    )
    messages = [
        {
            "role": "user",
            "content": text + "\n\nSummarise the text above in two sentences.",
        }
    ]
    out = await engine.generate(
        messages=messages, max_tokens=a.max_tokens, temperature=0, enable_thinking=False
    )
    print("prompt spans seen by flashnext.prefill:", SPANS, flush=True)
    for (label, sc), n in sorted(COUNTS.items()):
        print(f"count {label:22s} scope={sc:8s} {n}", flush=True)
    print("generated:", repr(out.get("text", out)[:200]), flush=True)
    await engine.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text-file")
    ap.add_argument("--tokens", type=int, default=3000)
    ap.add_argument("--max-tokens", type=int, default=32)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
