"""real-model smoke: confirm the default fast-path sampler with
temperature>0 + top_p produces valid, coherent output on a real model (both
streaming and non-streaming), after the temp-position fix.

Run isolated: PYTHONPATH=. uv run python scripts/realmodel/smoke_sampler.py
"""

import asyncio

MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


async def main():
    from yunshu_engine.vlm_engine import VLMEngine

    eng = VLMEngine(MODEL, text_mode=True)
    await eng.start()
    msgs = [{"role": "user", "content": "Name three primary colors."}]

    # Non-streaming, temp>0 + top_p (exercises _build_noncached_sampler_text).
    out = await eng.generate(msgs, max_tokens=40, temperature=0.8, top_p=0.9, seed=42)
    ns_text = out["text"]
    print("[non-stream temp=0.8 top_p=0.9]:", repr(ns_text[:120]))
    assert ns_text.strip(), "non-streaming produced empty output"

    # Streaming, same params (exercises make_sampler streaming path).
    chunks = []
    async for o in eng.generate_stream(
        msgs, max_tokens=40, temperature=0.8, top_p=0.9, seed=42
    ):
        chunks.append(o.new_text or "")
    st_text = "".join(chunks)
    print("[stream     temp=0.8 top_p=0.9]:", repr(st_text[:120]))
    assert st_text.strip(), "streaming produced empty output"

    # Combined top_k + top_p + temp (the precise trigger).
    out2 = await eng.generate(
        msgs, max_tokens=40, temperature=1.3, top_p=0.8, top_k=40, seed=7
    )
    print("[non-stream temp=1.3 top_p=0.8 top_k=40]:", repr(out2["text"][:120]))
    assert out2["text"].strip(), "combined-filter sampling produced empty output"

    await eng.stop()
    print("\nW721/real-model sampler smoke: PASS")


if __name__ == "__main__":
    asyncio.run(main())
