"""Which APC checkpoint boundaries a text-mode chat gets: stride, assistant header ids and the cut list of turn 1 and 2.

Run through gpuq: textapc_boundary_probe.py MODEL_DIR [--strip]
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


async def main(model: str) -> int:
    from yunshu_engine.engine import Engine as VLMEngine

    eng = VLMEngine(model, text_mode=True)
    await eng.start()
    be = eng._apc_backend
    print("stride", eng._apc_prefill_stride, "alignment", be.prefill_alignment)
    print(
        "header",
        be.prefill_assistant_header,
        "end",
        be.prefill_message_end,
        "bt",
        be.prefill_boundary_tokens,
    )
    tok = eng._tokenizer
    t1 = [{"role": "user", "content": "hello there, how are you today? " * 12}]
    t2 = [
        *t1,
        {"role": "assistant", "content": "fine thanks"},
        {"role": "user", "content": "and then?"},
    ]
    for name, msgs in (("t1", t1), ("t2", t2)):
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tok.encode(text, add_special_tokens=False)
        print(name, len(ids), "tail text", repr(text[-120:]))
        print(name, "semantic", sorted(be.semantic_boundaries(ids)))
        print(name, "floor", be.exact_cache_min_tokens)
    import logging

    from yunshu_engine import apc_manager as am

    orig = am._Coordinator.checkpoint_lengths

    def spy(self, token_ids, media, **kw):
        out = orig(self, token_ids, media, **kw)
        print(
            "CKPTS",
            len(token_ids),
            out,
            "kw",
            kw,
            "final",
            self.checkpoint_len(token_ids, media),
            flush=True,
        )
        return out

    am._Coordinator.checkpoint_lengths = spy

    logging.basicConfig(level=logging.INFO, format="LOG %(name)s: %(message)s")
    for name, msgs in (("t1", t1), ("t2", t2)):
        out = await eng.generate(
            messages=msgs, max_tokens=4, temperature=0.0, enable_thinking=False
        )
        print(name, "cached", out["cached_tokens"], flush=True)
    await eng.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1])))
