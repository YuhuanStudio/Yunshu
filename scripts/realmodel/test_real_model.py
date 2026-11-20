"""Real model smoke test for the default serving path (VLMEngine).

Run manually with: PYTHONPATH=. uv run python scripts/realmodel/test_real_model.py [model]

Loads a small MLX model and checks:
1. VLMEngine.start() — model + tokenizer load
2. stream_chat() — streaming deltas, formatted as OpenAI SSE chunks
3. chat() — non-streaming completion
4. repeating the conversation reports cached_tokens > 0 (the prompt cache is stored and found)

Thinking is disabled for the requests: Qwen3.5-class models think by default and 50 tokens would end inside the
reasoning, so the answer check could never pass.

Default model is a small 4-bit checkpoint (~300 MB download on first run).
"""

import asyncio
import sys
import time

TEST_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


async def main(model: str) -> int:
    from yunshu_engine.vlm_engine import VLMEngine
    from yunshu_gateway.streaming import format_openai_chunk, format_openai_done

    print("=== Yunshu Real Model Smoke Test ===")
    print(f"Model: {model}\n")

    print("[1/3] Loading model...")
    engine = VLMEngine(model, text_mode=True)
    t0 = time.time()
    await engine.start()
    print(f"      Loaded in {time.time() - t0:.1f}s")

    print("[2/3] Streaming chat...")
    t0 = time.time()
    first = None
    text = ""
    finish = None
    async for out in engine.generate_stream(
        messages=[{"role": "user", "content": "What is 2+2? Answer briefly."}],
        max_tokens=50,
        temperature=0.0,
        enable_thinking=False,
    ):
        if out.new_text:
            first = first or time.time() - t0
            format_openai_chunk(
                completion_id="smoke",
                model=model,
                delta_content=out.new_text,
                finish_reason=out.finish_reason,
            )
            sys.stdout.write(out.new_text)
            sys.stdout.flush()
            text += out.new_text
        if out.finished:
            finish = out.finish_reason
            break
    format_openai_done()
    print(
        f"\n      finish={finish} first_token={first or 0:.3f}s total={time.time() - t0:.1f}s"
    )

    print("[3/3] Non-streaming chat...")
    t0 = time.time()
    out = await engine.generate(
        messages=[{"role": "user", "content": "Say hello in French."}],
        max_tokens=20,
        temperature=0.0,
        enable_thinking=False,
    )
    print(
        f"      {out['text']!r} finish={out['finish_reason']} tokens={out['completion_tokens']}"
    )
    print(f"      Time: {time.time() - t0:.1f}s")

    print("[4/4] Second turn (prefix reuse)...")
    # long enough to cross the prefix cache's 64-token checkpoint grid (a short prompt leaves nothing to reuse)
    background = "The quick brown fox jumps over the lazy dog. " * 40
    turn1 = [{"role": "user", "content": f"{background}\nWhat is 2+2? Answer briefly."}]
    reply1 = await engine.generate(
        messages=turn1, max_tokens=50, temperature=0.0, enable_thinking=False
    )
    # the same conversation again: its stored cache must be found
    second = await engine.generate(
        messages=turn1, max_tokens=50, temperature=0.0, enable_thinking=False
    )
    print(
        f"      cached_tokens={second['cached_tokens']} finish={second['finish_reason']}"
    )

    # a real follow-up: the history re-rendered (the template drops the earlier turn's <think> block), which
    # diverges from the cached prompt at the assistant turn's start
    follow = await engine.generate(
        messages=[
            *turn1,
            {"role": "assistant", "content": reply1["text"]},
            {"role": "user", "content": "And times 3? Answer briefly."},
        ],
        max_tokens=50,
        temperature=0.0,
        enable_thinking=False,
    )
    print(f"      follow-up cached_tokens={follow['cached_tokens']}")

    from yunshu_engine import fallbacks

    failed = fallbacks.counts().get("apc_store_failed")
    await engine.stop()
    ok = (
        "4" in text
        and finish == "stop"
        and bool(out["text"].strip())
        and second["cached_tokens"] > 0
        and follow["cached_tokens"] > 0
        and second["finish_reason"] == "stop"
        and not failed
    )
    if failed:
        print(f"      apc_store_failed: {failed}")
    print("\n=== PASS ===" if ok else "\n=== FAIL ===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else TEST_MODEL)))
