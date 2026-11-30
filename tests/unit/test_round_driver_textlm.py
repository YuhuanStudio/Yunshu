"""Round driver, generic layer over a text checkpoint (an mlx-vlm text model, the class every text-only checkpoint loads as).

A tiny random llama (``mlx_vlm.models.llama.Model``, CPU float32, no download) is driven on the generic layer. The
tests pin: a row's greedy tokens equal a plain greedy loop over the same model, concurrent rows equal their solo runs,
the cache is the prefix-cache class, and the embeddings are the token embedding.
"""

from __future__ import annotations

import pytest

from tests.support.round_driver_textlm_support import (  # noqa: F401,F811
    ARGS,
    VOCAB,
    make,
    mx,
    prompt,
    request,
    run,
    tiny_model,
)


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def reference(model, ids, n):
    """A plain greedy loop of ``n`` tokens over the model's own language model and caches."""
    lm = model.language_model
    cache = lm.make_cache()
    logits = lm(mx.array(ids, dtype=mx.int32)[None], cache=cache).logits
    got = []
    for _ in range(n):
        tok = int(mx.argmax(logits[0, -1]).item())
        got.append(tok)
        logits = lm(mx.array([[tok]], dtype=mx.int32), cache=cache).logits
    return got


def test_rows_equal_a_plain_greedy_loop():
    model = tiny_model()
    adapter = model
    for ids in (prompt(20), prompt(5, salt=3)):
        d = make(adapter)
        r = request(adapter, ids, n=10)
        got = run(d, [r])[r.handle]
        assert got == reference(model, ids, 10)


def test_concurrent_rows_equal_their_solo_runs():
    model = tiny_model()
    adapter = model
    a, b = prompt(20), prompt(7, salt=2)
    solo_a = run(make(adapter), [request(adapter, a, n=12, handle="a")])["a"]
    solo_b = run(make(adapter), [request(adapter, b, n=12, handle="b")])["b"]
    together = run(
        make(adapter),
        [request(adapter, a, n=12, handle="a"), request(adapter, b, n=12, handle="b")],
    )
    assert together["a"] == solo_a
    assert together["b"] == solo_b
    # a row that joins while another is decoding gets the same tokens too
    staggered = run(
        make(adapter),
        [request(adapter, a, n=12, handle="a"), request(adapter, b, n=12, handle="b")],
        join_at={"b": 4},
    )
    assert staggered["a"] == solo_a
    assert staggered["b"] == solo_b


def test_make_cache_is_the_prefix_cache_class_per_layer():
    from mlx_vlm.apc import model_apc_plan
    from mlx_vlm.models.cache import KVCache

    adapter = tiny_model()
    cache = adapter.language_model.make_cache()
    assert len(cache) == ARGS["num_hidden_layers"]
    assert all(isinstance(c, KVCache) for c in cache)
    assert model_apc_plan(adapter.language_model).restorable


def tiny_gemma3(seed: int = 0, window: int = 8):
    from mlx_vlm.models import gemma3_text

    mx.random.seed(seed)
    args = gemma3_text.ModelConfig.from_dict(
        dict(
            model_type="gemma3_text",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            query_pre_attn_scalar=16,
            vocab_size=VOCAB,
            sliding_window=window,
            sliding_window_pattern=2,
            max_position_embeddings=512,
        )
    )
    model = gemma3_text.Model(args)
    mx.eval(model.parameters())
    return model


def test_gemma3_text_sliding_layers_are_admitted_by_the_prefix_cache_and_snapshot_exactly():
    """The row's ring is mlx-vlm's RotatingKVCache, the model is admitted, a prompt longer than the window decodes
    to the plain greedy loop's tokens, and the clone every store takes restores the same ring."""
    from mlx_vlm.apc_adapters import clone_cache_entry
    from mlx_vlm.models.cache import RotatingKVCache

    from yunshu_engine.apc_manager import prefix_cache_refusal

    model = tiny_gemma3()
    adapter = model
    assert prefix_cache_refusal(adapter.language_model) is None
    ids = prompt(21)  # window 8: the ring has wrapped
    d = make(adapter)
    r = request(adapter, ids, n=12)
    assert run(d, [r])[r.handle] == reference(model, ids, 12)

    cache = adapter.language_model.make_cache()
    adapter.language_model(mx.array(ids, dtype=mx.int32)[None], cache=cache)
    adapter.language_model(mx.array([[5]], dtype=mx.int32), cache=cache)
    rings = [c for c in cache if isinstance(c, RotatingKVCache)]
    assert len(rings) == 2
    for c in rings:
        out = clone_cache_entry(c, min_capacity_tokens=None, eval_targets=[])
        assert out is not None and out is not c
        assert (out.offset, out._idx, out.max_size, out.keep) == (
            c.offset,
            c._idx,
            c.max_size,
            c.keep,
        )
        assert mx.array_equal(out.keys, c.keys).item()
        assert mx.array_equal(out.values, c.values).item()


def test_embeddings_are_the_token_embedding():
    model = tiny_model()
    ids = mx.array(prompt(4), dtype=mx.int32)[None]
    embeds = model.get_input_embeddings(ids, None, mask=None).to_dict()["inputs_embeds"]
    assert embeds.shape == (1, 4, ARGS["hidden_size"])
    assert mx.array_equal(embeds, model.language_model.model.embed_tokens(ids)).item()


def test_a_lone_row_with_a_static_ban_decodes_pipelined_with_the_same_tokens():
    """A checkpoint's default suppress list is a static ban: it must not turn the lone row's pipelined decode off
    (that cost the text path's 4-13% decode speed), and the tokens must equal the serial step's."""
    from yunshu_engine.batch_runner import TokenMaskProcessor

    model = tiny_model()
    adapter = model
    ids = prompt(20)

    def decode(logprobs, serial=False):
        d = make(adapter)
        r = request(adapter, ids, n=12)
        r.processors = [TokenMaskProcessor(suppress=[3, 4, 5, VOCAB - 1])]
        if serial:  # an identity processor that reads the host context: the row decodes serially
            from yunshu_engine.sampling_processors import CustomLogitsProcessor

            r.processors.append(CustomLogitsProcessor(lambda ids, lg: lg))
        r.logprobs = logprobs  # a reporting row pipelines too (the report is read back with its token)
        d.add(r)
        tokens, ahead = [], 0
        while d.busy():
            tokens += [e.token for e in d.step()]
            ahead = max(ahead, d.ahead_steps)  # the idle step resets the counter
        return tokens, ahead

    serial, serial_ahead = decode(False, serial=True)
    reported, reported_ahead = decode(True)
    piped, piped_ahead = decode(False)
    assert serial_ahead == 0 and reported_ahead > 0 and piped_ahead > 0
    assert piped == serial and reported == serial


def test_custom_logits_processors_apply_per_row_in_the_vllm_convention():
    """A caller's ``(token_ids, logits) -> logits`` processor (python API) shapes only its own row: it sees the
    whole token history as a list, and a row with another processor or none is untouched (solo == concurrent)."""
    from yunshu_engine.batch_runner import CustomLogitsProcessor

    model = tiny_model()
    adapter = model
    ids = prompt(12)
    plain = run(make(adapter), [request(adapter, ids, n=8, handle="p")])["p"]
    seen: list = []

    def force_seven(token_ids, logits):
        seen.append(list(token_ids))
        return logits.at[..., 7].add(1e4)

    def ban_plain_first(token_ids, logits):
        return logits.at[..., plain[0]].add(-1e4)

    def row(handle, fn):
        r = request(adapter, ids, n=8, handle=handle)
        if fn is not None:
            r.processors = [CustomLogitsProcessor(fn)]
        return r

    solo = run(make(adapter), [row("f", force_seven)])["f"]
    assert solo == [7] * 8
    assert seen[0] == ids and seen[1] == [*ids, 7]  # prompt, then prompt + generated
    together = run(
        make(adapter),
        [row("f", force_seven), row("b", ban_plain_first), row("p", None)],
    )
    assert together["f"] == solo
    assert together["p"] == plain
    assert together["b"][0] != plain[0]


def test_prefill_workspace_probe_stays_inside_the_vocab():
    # ids past the embedding table were an out-of-range gather: a flaky segfault on a 64-token model
    from yunshu_engine.round_driver import generic

    lm = tiny_model().language_model
    assert generic._probe_vocab(lm) == VOCAB - 1
    assert generic.measure_prefill_workspace(lm, step=64) is not None
