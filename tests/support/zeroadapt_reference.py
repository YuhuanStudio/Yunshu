"""Reference equivalence: does the engine compute what the model's own mlx-vlm code computes?

The census cells that need only the engine (apc == cold, solo == concurrent, no 5xx) cannot see an engine that is consistently wrong. This
one runs stock mlx-vlm (``load`` + ``stream_generate``, greedy) on the same checkpoint directory and the same rendered prompt (the text the
engine's own ``/apply-template`` returns, so the template is not what differs) and compares it with the engine's greedy reply step by step:

* the generated text is equal;
* for every step the five highest log-probabilities (sorted values, which need no token-id mapping) agree within ``TOL``.

A short prompt and a long one (past the engine's prefill chunk) are compared. Returns ``None`` when equivalent, else the first difference.

Exact rule (``compare``): for every greedy step the chosen token must be the same (the engine's logprob ``token`` against stock's decoded token id;
a token the engine hides from its own text is skipped) and each of the five highest log-probabilities must agree within
``|diff| <= TOL + TOL_REL * |stock value|`` (1e-3 + 1e-4 * |lp|; a -10 log-probability may move 0.002). A different token is a failure, whatever the
log-probabilities, unless the step is a declared near-tie (stock's top-2 gap below that same tolerance): then the walk stops there, the continuations
are different contexts. The decoded text is informational (the engine hides frame / thinking marker tokens that stock prints).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# fp32 on the CPU device; a clean engine on the same classes is bit-exact (max diff 0) and chunked vs one-piece prefill differs by ~1e-6
TOL = 1e-3
# plus a relative part: a -10 log-probability may move 0.002. A 1% scale on one layer's MLP moves it by 0.004 and is caught
TOL_REL = 1e-4
STEPS = 16
TOP = 5


def _cpu_working_set_bytes() -> int:
    """The working set a CPU-device run reports: three quarters of host memory (Metal's own default rule), not a fixed figure.

    A fixed 8 GiB was below the test process's own footprint late in a long suite (11.8 GiB on the M3 after 27,000 tests, the
    admission gate subtracts the footprint), so the gate then refused every request with "0.00 GiB free" (a harness number, not a finding)."""
    from yunshu_engine import memory_admission as ma

    return int(ma.total_memory_bytes() * 3 // 4)


def _device_info_for_cpu(mx: Any) -> None:
    """Stock mlx-vlm reads the Metal working-set size from ``device_info()``; the CPU device has none (a harness device, not a finding)."""
    for owner in (mx, getattr(mx, "metal", None)):
        info = getattr(owner, "device_info", None)
        if info is None or getattr(info, "_zeroadapt_patched", False):
            continue

        def patched(info=info):
            d = dict(info())
            d.setdefault("max_recommended_working_set_size", _cpu_working_set_bytes())
            d.setdefault("memory_size", 16 << 30)
            return d

        patched._zeroadapt_patched = True  # type: ignore[attr-defined]
        owner.device_info = patched


def stock_steps(
    model_dir: Path, prompt: str, image_path: str | None, max_tokens: int = STEPS
) -> tuple[str, list[list[float]]]:
    """(text, per-step top-``TOP`` log-probabilities, descending) from stock mlx-vlm; the decoded token of each step is left in ``stock_steps.tokens``."""
    import mlx.core as mx
    import numpy as np
    from mlx_vlm import load, stream_generate

    _device_info_for_cpu(mx)
    model, processor = load(str(model_dir))
    text, tops = [], []
    stock_steps.tokens = []  # type: ignore[attr-defined]
    tokenizer = getattr(processor, "tokenizer", processor)
    stock_steps.prompt_tokens = 0  # type: ignore[attr-defined]
    kwargs: dict[str, Any] = {"max_tokens": max_tokens, "temperature": 0.0}
    if image_path:
        kwargs["image"] = [image_path]
    for result in stream_generate(model, processor, prompt, **kwargs):
        text.append(result.text)
        stock_steps.prompt_tokens = result.prompt_tokens or stock_steps.prompt_tokens  # type: ignore[attr-defined]
        if result.logprobs is not None:
            stock_steps.tokens.append(tokenizer.decode([int(result.token)]))  # type: ignore[attr-defined]
            lp = np.asarray(mx.array(result.logprobs).astype(mx.float32))
            tops.append(
                sorted(
                    (float(v) for v in np.partition(lp.reshape(-1), -TOP)[-TOP:]),
                    reverse=True,
                )
            )
    return "".join(text), tops


def stock_steps_lm(
    model_dir: Path, prompt: str, max_tokens: int = STEPS
) -> tuple[str, list[list[float]]]:
    """The same from the mlx-lm library (greedy), the reference for a checkpoint the engine serves through mlx-lm's own classes (text loader)."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load, stream_generate

    model, tokenizer = load(str(model_dir))
    text, tops = [], []
    stock_steps.tokens = []  # type: ignore[attr-defined]
    stock_steps.prompt_tokens = 0  # type: ignore[attr-defined]
    for result in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens):
        text.append(result.text)
        stock_steps.prompt_tokens = result.prompt_tokens  # type: ignore[attr-defined]
        stock_steps.tokens.append(tokenizer.decode([int(result.token)]))  # type: ignore[attr-defined]
        lp = np.asarray(mx.array(result.logprobs).astype(mx.float32))
        tops.append(
            sorted(
                (float(v) for v in np.partition(lp.reshape(-1), -TOP)[-TOP:]),
                reverse=True,
            )
        )
    return "".join(text), tops


def _gate_numbers() -> str:
    """The raw numbers the memory admission gate compared (a refusal's message only carries the result)."""
    import mlx.core as mx

    from yunshu_engine import memory_admission as ma

    gib = float(1 << 30)
    limit = ma.gate_limit(None, ma.working_set_bytes())
    return (
        f"limit={None if limit is None else limit / gib:.2f} active={mx.get_active_memory() / gib:.2f} "
        f"cache={mx.get_cache_memory() / gib:.2f} footprint={ma.process_footprint() / gib:.2f} GiB"
    )


def engine_steps(
    client: Any,
    messages: list[dict],
    max_tokens: int = STEPS,
    template_messages: list[dict] | None = None,
) -> tuple[str, list[list[float]], str]:
    """(text, per-step top-``TOP`` log-probabilities, rendered prompt) from the engine through the real gateway."""
    # no thinking switch: both sides take the template's and the engine's own defaults (a thinking-off mapping would not
    kw: dict = {}
    # reach the /apply-template route, and the two prompts would differ by the effort tokens, not by the model)
    rendered = client.post(
        "/apply-template", json={"messages": template_messages or messages, **kw}
    )
    prompt = rendered.json()["prompt"] if rendered.status_code == 200 else ""
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "logprobs": True, "top_logprobs": TOP, **kw,
        },
    )  # fmt: skip
    if r.status_code != 200:
        raise AssertionError(
            f"engine answered {r.status_code}: {r.text[:200]} [{_gate_numbers()}]"
        )
    engine_steps.prompt_tokens = r.json().get("usage", {}).get("prompt_tokens")  # type: ignore[attr-defined]
    choice = r.json()["choices"][0]
    content = choice["logprobs"]["content"]
    tops = [
        sorted((e["logprob"] for e in c.get("top_logprobs", [])), reverse=True)[:TOP]
        for c in content
    ]
    engine_steps.tokens = [c.get("token", "") for c in content]  # type: ignore[attr-defined]
    message = choice["message"]
    # reasoning and answer together: with a thinking template the greedy tokens may all be reasoning, which the engine splits off
    return (
        (message.get("reasoning_content") or "") + (message.get("content") or ""),
        tops,
        prompt,
    )


def compare(
    ref_text: str,
    ref_tops: list[list[float]],
    eng_text: str,
    eng_tops: list[list[float]],
    text_checked: bool = True,  # kept for the callers; the text is informational
    rel: float | None = None,
    ref_tokens: list[str] | None = None,
    eng_tokens: list[str] | None = None,
) -> str | None:
    """None when equivalent under the rule in the module docstring, else the first difference."""
    rel = TOL_REL if rel is None else rel
    n = min(len(ref_tops), len(eng_tops))
    for i in range(n):
        near_tie = len(ref_tops[i]) > 1 and ref_tops[i][0] - ref_tops[i][
            1
        ] <= TOL + rel * abs(ref_tops[i][0])
        if (
            ref_tokens is not None
            and eng_tokens is not None
            and i < min(len(ref_tokens), len(eng_tokens))
        ):
            rt, et = ref_tokens[i], eng_tokens[i]
            if et and rt != et:
                if near_tie:
                    # a declared near-tie: the two greedy walks go different ways from here, nothing further is comparable
                    break
                return f"step {i} chose a different token: stock {rt!r} engine {et!r} (top-2 gap {ref_tops[i][0] - ref_tops[i][1]:.5f} is not a near-tie)"
        for k, (a, b) in enumerate(zip(ref_tops[i], eng_tops[i], strict=False)):
            if abs(a - b) > TOL + rel * abs(a):
                step0 = f"; step 0 top-1 stock {ref_tops[0][0]:.4f} engine {eng_tops[0][0]:.4f}"
                return (
                    f"step {i} top-{k + 1} log-probability: stock {a:.5f} engine {b:.5f} (|diff| {abs(a - b):.5f} > "
                    f"{TOL} + {rel:.1e} * |lp|); text stock {ref_text[:40]!r} engine {eng_text[:40]!r}{step0}"
                )
    if abs(len(ref_tops) - len(eng_tops)) > 1:
        return f"step counts differ: stock {len(ref_tops)} engine {len(eng_tops)}"
    return None


def max_logprob_diff(ref_tops: list[list[float]], eng_tops: list[list[float]]) -> float:
    return max(
        (
            abs(a - b)
            for r, e in zip(ref_tops, eng_tops, strict=False)
            for a, b in zip(r, e, strict=False)
        ),
        default=0.0,
    )


def reference_cell(
    client: Any,
    model_dir: Path,
    prompts: dict[str, list[dict]],
    image_path: str | None = None,
    template_prompts: dict[str, list[dict]] | None = None,
    engine: Any = None,
) -> tuple[str, str]:
    """('pass' | 'fail', reason) over every named prompt. ``template_prompts``: the same conversations with the image as a bare
    ``{"type": "image"}`` part, which is what a chat template renders (the engine converts an ``image_url`` part before it renders)."""
    failures = []
    worst = [0.0]  # the largest log-probability difference seen, reported on a pass
    for name, messages in prompts.items():
        seen: list[str] = []
        runner = getattr(engine, "_batch_runner", None)
        original = getattr(runner, "prepare_media", None)
        # the exact prompt text the engine hands the processor for this request
        if original is not None:

            def recording(prompt, *a, **k):
                seen.append(prompt)
                return original(prompt, *a, **k)

            runner.prepare_media = recording
        try:
            eng_text, eng_tops, rendered = engine_steps(
                client, messages, template_messages=(template_prompts or {}).get(name)
            )
        finally:
            if original is not None:
                runner.prepare_media = original
        if seen:
            rendered = seen[-1]
        if not rendered:
            failures.append(f"{name}: no rendered prompt")
            continue
        try:
            # served through mlx-lm's classes: that library is the reference
            if getattr(engine, "_text_mode", False):
                ref_text, ref_tops = stock_steps_lm(model_dir, rendered)
            else:
                ref_text, ref_tops = stock_steps(
                    model_dir, rendered, image_path if "image" in name else None
                )
        except Exception as exc:  # noqa: BLE001 - stock mlx-vlm could not run the prompt: say which
            # the reference cannot run: not an engine finding
            failures.append(
                f"{name}: NA stock raised {exc!r:.140} on prompt {rendered[:160]!r}"
            )
            continue
        # NaN or a numerically broken stock (log-probabilities of -1e5)  # NaN: the reference itself is unusable on this tiny
        if any(v != v or v < -1e4 for step in ref_tops for v in step):
            failures.append(
                f"{name}: NA stock mlx-vlm produced NaN logits (random weights); the engine's step 0 top-1 is {eng_tops[0][0]:.4f}"
            )
            continue
        worst[0] = max(worst[0], max_logprob_diff(ref_tops, eng_tops))
        why = compare(
            ref_text,
            ref_tops,
            eng_text,
            eng_tops,
            ref_tokens=list(getattr(stock_steps, "tokens", [])),
            eng_tokens=list(getattr(engine_steps, "tokens", [])),
        )
        if why:
            failures.append(
                f"{name}: {why}; prompt tokens stock {getattr(stock_steps, 'prompt_tokens', '?')} "
                f"engine {getattr(engine_steps, 'prompt_tokens', '?')}"
            )
    real = [f for f in failures if ": NA " not in f]
    if real:
        return "fail", "; ".join(failures)[:400]
    if failures:
        return "na", "; ".join(failures)[:300]
    return "pass", f"max |log-probability diff| {worst[0]:.2e}"


def prompts_text() -> dict[str, list[dict]]:
    # well past the census's 64-token prefill chunk
    long = "The quick brown fox jumps over the lazy dog. " * 24
    return {
        "short": [{"role": "user", "content": "hello there"}],
        "long": [{"role": "user", "content": long}],
    }


# a draft head, a recomputed buffer, a tied head: not the model's tensors
HARMLESS_DROPPED = ("mtp.", "rotary_emb.inv_freq", "lm_head.weight")


def dropped_weights_cell(engine):
    """The loader's list of checkpoint tensors the model has no parameter for must be empty (a silently dropped tensor is a wrong model:
    Inkling-2's NVFP4 outer scales were dropped and the experts came out ~2e4 times too large)."""
    dropped = getattr(engine, "_dropped_weights", None)
    if dropped is None:
        return ("na", "this loader reports no dropped-weights list")
    bad = [k for k in dropped if not any(h in k for h in HARMLESS_DROPPED)]
    if bad:
        return (
            "fail",
            f"{len(bad)} checkpoint tensors the loader dropped, first {bad[:5]}",
        )
    return ("pass", "")


def scale_init_file(path: Path) -> None:
    """Rewrite a tiny checkpoint's weights with a sane scaled init so stock mlx-vlm produces finite logits: matrices ~ N(0, 0.05), norm
    scales 1, the linear-attention decay (``A_log`` = log of 1..16, ``dt_bias`` 1, ``D`` 1). Random default inits can overflow a gated
    delta recurrence, which made the stock reference NaN while the engine's own kernels stayed finite."""
    import mlx.core as mx

    mx.random.seed(7)
    weights = mx.load(str(path))
    out = {}
    for name, w in weights.items():
        low = name.lower()
        if not mx.issubdtype(w.dtype, mx.floating):
            out[name] = w
        elif low.endswith("a_log"):
            out[name] = (
                mx.log(mx.linspace(1.0, 16.0, int(w.size)))
                .reshape(w.shape)
                .astype(w.dtype)
            )
        elif (
            low.endswith(("dt_bias", ".d"))
            or low.endswith("norm.weight")
            or "layernorm" in low
        ):
            out[name] = mx.ones(w.shape, dtype=w.dtype)
        elif w.ndim >= 2:
            out[name] = (mx.random.normal(w.shape) * 0.05).astype(w.dtype)
        else:
            out[name] = w
    mx.save_safetensors(str(path), out, metadata={"format": "mlx"})


__all__ = [
    "HARMLESS_DROPPED",
    "TOL",
    "dropped_weights_cell",
    "compare",
    "engine_steps",
    "prompts_text",
    "reference_cell",
    "scale_init_file",
    "stock_steps",
    "stock_steps_lm",
]
