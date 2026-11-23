"""DenseBatch: all decoding rows of a dense attention + SwiGLU model in one forward (CPU float32, tiny llama).

The Metal ragged kernel and the row-exact quantized kernel are GPU-only; here the batch reads the same slot buffers
through the reference attention and the model's own linears. What is pinned: the structural probe, that rows decode the
same tokens as the generic per-row layer (solo, together, staggered), and that the cache a finished row gets back equals
the one a lone run builds."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from tests.unit.driver_layers import layer  # noqa: E402
from tests.unit.test_round_driver_textlm import prompt, request  # noqa: E402
from yunshu_engine.arch import registry  # noqa: E402
from yunshu_engine.round_driver import (
    dense,  # noqa: E402
    textlm,  # noqa: E402
)
from yunshu_engine.round_driver import driver as drv  # noqa: E402
from yunshu_engine.round_driver.layer import (  # noqa: E402
    language_model,
)

VOCAB = 64
ARGS = dict(
    model_type="llama",
    hidden_size=64,
    num_hidden_layers=2,
    intermediate_size=128,
    num_attention_heads=2,
    num_key_value_heads=1,  # GQA 2:1, head_dim 32
    rms_norm_eps=1e-5,
    vocab_size=VOCAB,
    max_position_embeddings=512,
    attention_bias=True,  # Qwen2-style q/k/v biases
)


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def tiny_dense(seed: int = 0):
    from mlx_lm.models import llama

    mx.random.seed(seed)
    model = llama.Model(llama.ModelArgs(**ARGS))
    mx.eval(model.parameters())
    return model


def make(adapter, dense_layer: bool, chunk: int = 8, kv_format: str = "bf16"):
    lm = language_model(adapter)
    return drv.RoundDriver(
        adapter,
        layer=layer("dense" if dense_layer else "generic", lm),
        stop_tokens=set(),
        chunk=chunk,
        apc=None,
        kv_format=kv_format,
    )


def test_supports_is_structural():
    assert dense.supports(textlm.TextLM(tiny_dense()))
    # a q/k-normed block (Qwen3) is served by the registered QKNormGQA block; a block with attention sinks is not
    from mlx_lm.models import qwen3

    cfg = dict(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=1,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        max_position_embeddings=512,
        rope_theta=1e6,
        tie_word_embeddings=True,
    )
    qk_normed = qwen3.Model(qwen3.ModelArgs.from_dict(cfg))
    # QKNormGQA is registered but not adopted until a real Qwen3 identity run passes (dense._UNPROVEN)
    assert not dense.supports(textlm.TextLM(qk_normed))
    qk_normed.model.layers[0].self_attn.sinks = mx.zeros((2,))
    assert not dense.supports(textlm.TextLM(qk_normed))
    assert not dense.supports(object())


def test_a_float_model_is_not_row_exact():
    # unquantized projections run a batched GEMM whose rows are not invariant: the engine keeps such models generic
    assert not dense.rows_exact(textlm.TextLM(tiny_dense()))


def test_the_driver_picks_the_dense_batch_only_on_request():
    adapter = textlm.TextModelAdapter(tiny_dense())
    assert type(make(adapter, True).batch) is dense.DenseBatch
    assert type(make(adapter, False).batch).__name__ == "GenericBatch"


def _prefilled(model, prompt_ids):
    """A decoding row as the driver hands it to the batch: its own prompt cache holding the whole prompt."""
    from types import SimpleNamespace

    lm = textlm.TextLM(model)
    cache = lm.make_cache()
    lm(mx.array(prompt_ids, dtype=mx.int32)[None], cache=cache)
    mx.eval([c.keys for c in cache])
    return SimpleNamespace(
        cache=cache, n=len(prompt_ids), slot=None, generated=0, first=prompt_ids[-1]
    )


FEEDS = {  # the token each row feeds at its decode steps (fixed, so logits are compared independently of sampling)
    0: [9, 21, 30, 5, 44, 17],
    1: [14, 3, 52, 8, 27, 33],
    2: [40, 11, 6, 58, 2, 19],
}
PROMPTS = {0: prompt(20), 1: prompt(7, salt=2), 2: prompt(13, salt=5)}


def _dense_logits(model, rows_wanted, join_at=None, steps=6):
    """logits[row][step] of ``DenseBatch`` with the given rows joining at their step in ``join_at``."""
    join_at = join_at or {}
    lm = textlm.TextLM(model)
    batch = dense.DenseBatch(lm)
    out = {r: [] for r in rows_wanted}
    joined, tick = {}, 0
    while any(len(out[r]) < steps for r in rows_wanted):
        for r in rows_wanted:
            if r not in joined and join_at.get(r, 0) <= tick:
                joined[r] = _prefilled(model, PROMPTS[r])
                batch.join([joined[r]])
        live = [r for r in rows_wanted if r in joined and len(out[r]) < steps]
        if live:
            order = [r for r in live]
            batch.rows = [joined[r] for r in order]
            tokens = mx.array([FEEDS[r][len(out[r])] for r in order], dtype=mx.int32)
            logits = batch.forward([1] * len(order), tokens)
            mx.eval(logits)
            for b, r in enumerate(order):
                out[r].append(logits[b])
            batch.commit([1] * len(order))
        tick += 1
    return out


def test_solo_equals_concurrent_equals_staggered_bitwise_on_the_logits():
    """The hard gate: a row's logits do not depend on which other rows share the batch or when they joined."""
    model = tiny_dense()
    solo = {r: _dense_logits(model, [r])[r] for r in PROMPTS}
    together = _dense_logits(model, list(PROMPTS))
    staggered = _dense_logits(model, list(PROMPTS), join_at={1: 2, 2: 4})
    for r in PROMPTS:
        for step in range(6):
            assert mx.array_equal(solo[r][step], together[r][step]).item(), (r, step)
            assert mx.array_equal(solo[r][step], staggered[r][step]).item(), (r, step)


def test_dense_logits_stay_within_tolerance_of_the_generic_layer():
    """Across paths a different attention reduction may drift: bounded by max abs difference and KLD, not by
    token equality."""
    model = tiny_dense()
    lm = textlm.TextLM(model)
    dense_out = _dense_logits(model, list(PROMPTS))
    for r, ids in PROMPTS.items():
        cache = lm.make_cache()
        lm(mx.array(ids, dtype=mx.int32)[None], cache=cache)
        for step, tok in enumerate(FEEDS[r]):
            ref = lm(mx.array([[tok]], dtype=mx.int32), cache=cache)[0, -1]
            got = dense_out[r][step]
            assert float(mx.max(mx.abs(ref - got)).item()) < 1e-4, (r, step)
            p = mx.softmax(ref, axis=-1)
            kld = float(
                mx.sum(p * (mx.log(p) - mx.log(mx.softmax(got, axis=-1)))).item()
            )
            assert kld < 1e-8, (r, step, kld)


def test_a_row_in_the_batch_hands_its_cache_back_with_every_position():
    adapter = textlm.TextModelAdapter(tiny_dense())
    d = make(adapter, True)
    d.add(request(adapter, prompt(18), n=8))
    for _ in range(60):
        d.step()
        if d.batch.rows and d.batch.rows[0].generated >= 3:
            break
    live = d.batch.rows[0]
    d.batch.cut_out(live)
    assert live.cache is not None and live.cache[0].offset == live.n
    assert live.cache[0].keys.shape[2] >= live.n


def test_the_dense_layer_needs_quantized_projections():
    """A float model (batched GEMM, not row-invariant) stays on the generic layer."""
    from yunshu_engine.round_driver.layer import build_layer

    lm = textlm.TextLM(tiny_dense())
    assert build_layer(textlm.TextModelAdapter(tiny_dense())).name == "generic"
    assert registry.adapter("dense").probe(lm) is False  # float projections


def test_unsupported_names_the_first_mismatch():
    """The packed blocks are adopted by structure; a model that cannot take them says why (engagement log and the
    ``dense_layer_unsupported`` fallback counter read this string)."""
    from mlx_lm.models import qwen3

    lm = textlm.TextLM(tiny_dense())
    assert dense.unsupported(lm) is None
    assert "not quantized" in dense.why_not(lm)  # structure fits, projections are float
    cfg = dict(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=1,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        max_position_embeddings=512,
        rope_theta=1e6,
        tie_word_embeddings=True,
    )
    model = qwen3.Model(qwen3.ModelArgs.from_dict(cfg))
    assert "qk_norm_gqa has no executable block" in dense.unsupported(
        textlm.TextLM(model)
    )  # registered, not adopted: dense._UNPROVEN
    model.model.layers[0].self_attn.sinks = mx.zeros((2,))
    other = textlm.TextLM(model)
    assert "sinks" in dense.unsupported(other)
    assert dense.why_not(other) == dense.unsupported(other)
    assert "no decoder body" in dense.unsupported(object())


# -- n-gram windows on the dense layer (GS-DENSE): rows draft in the slot buffers and equal the plain run -----------------
from types import SimpleNamespace  # noqa: E402


class _Handle:
    def __init__(self):
        self.stats = SimpleNamespace(
            spec_drafted=0, spec_accepted=0, spec_rounds=0, spec_mode=None
        )


def _ngram_request(adapter, ids, n, ngram, handle, **kw):
    feats = adapter.get_input_embeddings(
        mx.array(ids, dtype=mx.int32)[None], None, mask=None
    )
    return drv.Request(
        ids,
        n,
        handle=handle,
        prompt_kwargs=feats.to_dict(),
        draft=False,
        ngram=ngram,
        **kw,
    )


def _run(d, reqs):
    out = {}
    for r in reqs:
        d.add(r)
    steps = 0
    while d.busy():
        for e in d.step():
            out.setdefault(e.handle, []).append(e)
        steps += 1
        assert steps < 400
    return out


def _dense_run(model, ids, n, ngram, kv_format="bf16", **kw):
    adapter = textlm.TextModelAdapter(model)
    d = make(adapter, True, kv_format=kv_format)
    h = _Handle()
    out = _run(d, [_ngram_request(adapter, ids, n, ngram, h, **kw)])
    return out[h], h


def test_the_dense_manifest_declares_ngram_windows():
    caps = registry.adapter("dense").caps
    assert caps.ngram is True, "the dense layer must declare n-gram speculation"
    assert registry.load("dense").MANIFEST


def test_a_dense_row_drafts_windows_and_equals_the_plain_run():
    model = tiny_dense()
    ids = prompt(12)
    on, h = _dense_run(model, ids, 48, ngram=True)
    off, off_h = _dense_run(model, ids, 48, ngram=False)
    assert [e.token for e in on] == [e.token for e in off]
    assert (
        h.stats.spec_mode == "ngram"
        and h.stats.spec_drafted > 0
        and h.stats.spec_accepted > 0
    )
    assert off_h.stats.spec_drafted == 0


def test_a_dense_logprobs_row_drafts_and_reports_the_plain_values():
    model = tiny_dense()
    ids = prompt(12)
    on, h = _dense_run(model, ids, 48, ngram=True, logprobs=True, top_logprobs=2)
    off, _ = _dense_run(model, ids, 48, ngram=False, logprobs=True, top_logprobs=2)
    assert h.stats.spec_drafted > 0 and h.stats.spec_accepted > 0
    assert [e.token for e in on] == [e.token for e in off]
    for a, b in zip(on, off, strict=True):
        assert (
            a.logprob["token_id"] == b.logprob["token_id"]
            if "token_id" in a.logprob
            else True
        )
        assert abs(a.logprob["logprob"] - b.logprob["logprob"]) < 1e-4


def test_concurrent_dense_rows_draft_side_by_side_and_equal_their_solo_runs():
    model = tiny_dense()
    adapter = textlm.TextModelAdapter(model)
    d = make(adapter, True)
    prompts = [prompt(12, 1), prompt(15, 2), prompt(9, 3)]
    hs = [_Handle() for _ in prompts]
    out = _run(
        d,
        [
            _ngram_request(adapter, p, 40, True, h)
            for p, h in zip(prompts, hs, strict=True)
        ],
    )
    for p, h in zip(prompts, hs, strict=True):
        solo, _ = _dense_run(model, p, 40, ngram=True)
        assert [e.token for e in out[h]] == [e.token for e in solo]
        assert h.stats.spec_drafted > 0 and h.stats.spec_accepted > 0, (
            "a concurrent dense row never drafted"
        )


def test_a_dense_window_leaves_the_slot_length_of_the_kept_tokens():
    model = tiny_dense()
    adapter = textlm.TextModelAdapter(model)
    d = make(adapter, True)
    h = _Handle()
    d.add(_ngram_request(adapter, prompt(12), 30, True, h))
    for _ in range(200):
        d.step()
        for r in d.batch.rows:
            # the keys the batch holds for a row never run past what the row emitted (a rejected tail is overwritten)
            assert d.batch._len[id(r)] <= r.n + dense.MAX_WINDOW
        if not d.busy():
            break


@pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="the row-exact quantized kernel and the ragged attention are Metal",
)
def test_quantized_dense_windows_equal_one_token_decode_bit_for_bit():
    """The identity gate on the real kernels (tiny quantized llama on the GPU): spec on == spec off, tokens and logprobs
    equal bit for bit, with the drafter engaged."""
    import mlx.nn as nn

    mx.set_default_device(mx.gpu)  # the autouse fixture restores the device
    model = tiny_dense(1)
    model.set_dtype(mx.bfloat16)  # the ragged attention kernel reads bf16 queries
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    assert registry.adapter("dense").probe(textlm.TextLM(model)), dense.why_not(
        textlm.TextLM(model)
    )
    for seed_ids in (prompt(12), prompt(20, 3)):
        on, h = _dense_run(
            model, seed_ids, 60, ngram=True, logprobs=True, top_logprobs=2
        )
        off, _ = _dense_run(
            model, seed_ids, 60, ngram=False, logprobs=True, top_logprobs=2
        )
        assert h.stats.spec_drafted > 0 and h.stats.spec_accepted > 0
        assert [e.token for e in on] == [e.token for e in off]
        assert [e.logprob for e in on] == [e.logprob for e in off], (
            "a window changed a reported logprob"
        )


def _stage_rows(model, ids, feed, windowed):
    """Per stage (attn / mlp / out of each layer, then the logits), the rows of the fed tokens: one window of
    ``len(feed)`` positions or ``len(feed)`` one-token steps over the same prefilled row."""
    lm = textlm.TextLM(model)
    batch = dense.DenseBatch(lm)
    row = _prefilled(model, ids)
    batch.join([row])
    batch.rows = [row]
    seqs = [feed] if windowed else [[t] for t in feed]
    stages: dict[str, list] = {}
    for toks in seqs:
        batch.trace = []
        logits = batch.forward([len(toks)], mx.array(toks, dtype=mx.int32))
        batch.trace.append(("logits", logits))
        mx.eval([a for _, a in batch.trace])
        for name, a in batch.trace:
            stages.setdefault(name, []).append(a)
        batch.commit([len(toks)])
    return {k: mx.concatenate(v, axis=0) for k, v in stages.items()}


@pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="the row-exact quantized kernel and the ragged attention are Metal",
)
@pytest.mark.parametrize("t", [2, 4])
def test_a_quantized_dense_window_row_equals_the_one_token_row_stage_by_stage(t):
    """Names the first stage where a window row differs from the same position decoded alone."""
    import mlx.nn as nn

    mx.set_default_device(mx.gpu)
    model = tiny_dense(1)
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    ids, feed = prompt(20), [9, 21, 30, 5, 44, 17][:t]
    win = _stage_rows(model, ids, feed, True)
    one = _stage_rows(model, ids, feed, False)
    assert list(win) == list(one)
    for name in win:
        assert mx.array_equal(win[name], one[name]).item(), (
            f"first divergent stage: {name}"
        )


@pytest.mark.skipif(
    not mx.metal.is_available(), reason="the int8 ragged kernel is Metal"
)
def test_int8_kv_dense_windows_equal_one_token_decode_bit_for_bit():
    """The lossy int8 KV option keeps spec on == spec off: a window position reads the same codes through the same
    per-head ragged kernel as a one-token step."""
    import mlx.nn as nn

    mx.set_default_device(mx.gpu)
    model = tiny_dense(1)
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    for ids in (prompt(12), prompt(20, 3)):
        on, h = _dense_run(
            model, ids, 60, ngram=True, kv_format="int8", logprobs=True, top_logprobs=2
        )
        off, _ = _dense_run(
            model, ids, 60, ngram=False, kv_format="int8", logprobs=True, top_logprobs=2
        )
        assert h.stats.spec_drafted > 0 and h.stats.spec_accepted > 0
        assert [e.token for e in on] == [e.token for e in off]
        assert [e.logprob for e in on] == [e.logprob for e in off], (
            "an int8-KV window changed a reported logprob"
        )
