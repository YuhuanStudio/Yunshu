"""Round driver, generic layer over an mlx-lm text checkpoint (``round_driver/textlm.py``, T7).

A tiny random llama (mlx-lm's own model class, CPU float32, no download) is wrapped by the adapter and
driven on the generic layer. The tests pin what T7 promises: a row's greedy tokens equal mlx-lm's
``generate_step`` on the same model, concurrent rows equal their solo runs, the cache is mlx-lm's own, the
call refuses what it does not carry, and a checkpoint on disk loads to the same model.
"""

from __future__ import annotations

import json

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

pytest.importorskip("mlx_lm")

from yunshu_engine.round_driver import textlm  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def reference(model, ids, n):
    """mlx-lm's own greedy generation of ``n`` tokens (``generate_step``, argmax sampler)."""
    from mlx_lm.generate import generate_step

    got = []
    for tok, _lp in generate_step(
        mx.array(ids, dtype=mx.int32), model, stream=mx.cpu, max_tokens=n
    ):
        got.append(int(tok))
    return got


def test_rows_equal_mlx_lm_generate_step_greedy():
    model = tiny_model()
    adapter = textlm.TextModelAdapter(model)
    for ids in (prompt(20), prompt(5, salt=3)):
        d = make(adapter)
        r = request(adapter, ids, n=10)
        got = run(d, [r])[r.handle]
        assert got == reference(model, ids, 10)


def test_concurrent_rows_equal_their_solo_runs():
    model = tiny_model()
    adapter = textlm.TextModelAdapter(model)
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

    adapter = textlm.TextModelAdapter(tiny_model())
    cache = adapter.language_model.make_cache()
    assert len(cache) == ARGS["num_hidden_layers"]
    assert all(isinstance(c, KVCache) for c in cache)
    # the prefix cache can restore these layers (mlx-lm's own KVCache is not eligible)
    assert model_apc_plan(adapter.language_model).restorable


def test_a_model_with_its_own_make_cache_keeps_its_geometry_in_the_prefix_cache_class():
    from mlx_lm.models.cache import RotatingKVCache as LmRotatingKVCache
    from mlx_vlm.models.cache import RotatingKVCache

    model = tiny_model()
    model.make_cache = lambda: [
        LmRotatingKVCache(max_size=8, keep=2) for _ in model.layers
    ]
    cache = textlm.TextLM(model).make_cache()
    assert all(type(c) is RotatingKVCache for c in cache)
    assert all((c.max_size, c.keep) == (8, 2) for c in cache)


def tiny_gemma3(seed: int = 0, window: int = 8):
    from mlx_lm.models import gemma3_text

    mx.random.seed(seed)
    args = gemma3_text.ModelArgs(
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
    model = gemma3_text.Model(args)
    mx.eval(model.parameters())
    return model


def test_gemma3_text_sliding_layers_are_admitted_by_the_prefix_cache_and_snapshot_exactly():
    """mlx-lm's own RotatingKVCache has no meta_state (every APC store of gemma3 text failed): the row's ring is mlx-vlm's
    class, the model is admitted, a prompt longer than the window decodes to mlx-lm's tokens, and the clone every store
    takes restores the same ring."""
    from mlx_vlm.apc_adapters import clone_cache_entry
    from mlx_vlm.models.cache import RotatingKVCache

    from yunshu_engine.apc_manager import prefix_cache_refusal

    model = tiny_gemma3()
    adapter = textlm.TextModelAdapter(model)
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


def test_logits_to_keep_keeps_the_last_rows_and_extra_kwargs_are_refused():
    model = tiny_model()
    lm = textlm.TextLM(model)
    ids = mx.array(prompt(6), dtype=mx.int32)[None]
    full = lm(ids, cache=lm.make_cache())
    last = lm(ids, cache=lm.make_cache(), logits_to_keep=1)
    assert last.shape == (1, 1, VOCAB)
    assert mx.allclose(last, full[:, -1:], atol=1e-6).item()
    with pytest.raises(ValueError, match="not carried"):
        lm(ids, cache=lm.make_cache(), rope_deltas=mx.zeros((1, 1), dtype=mx.int32))


def test_media_inputs_are_refused_and_embeddings_are_the_token_embedding():
    model = tiny_model()
    adapter = textlm.TextModelAdapter(model)
    ids = mx.array(prompt(4), dtype=mx.int32)[None]
    with pytest.raises(ValueError, match="no vision tower"):
        adapter.get_input_embeddings(ids, mx.zeros((1, 3, 8, 8)), mask=None)
    embeds = adapter.get_input_embeddings(ids, None, mask=None).to_dict()[
        "inputs_embeds"
    ]
    assert embeds.shape == (1, 4, ARGS["hidden_size"])
    assert mx.array_equal(embeds, model.model.embed_tokens(ids)).item()


def test_a_checkpoint_on_disk_loads_to_the_same_model(tmp_path):
    from mlx.utils import tree_flatten

    model = tiny_model(seed=5)
    (tmp_path / "config.json").write_text(json.dumps(ARGS))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    ids = prompt(9)
    mine = textlm.TextModelAdapter(model)
    want = run(make(mine), [request(mine, ids, n=6, handle="x")])["x"]
    loaded = textlm.load_text_model(tmp_path)
    got = run(make(loaded), [request(loaded, ids, n=6, handle="x")])["x"]
    assert got == want


def test_a_lone_row_with_a_static_ban_decodes_pipelined_with_the_same_tokens():
    """A checkpoint's default suppress list is a static ban: it must not turn the lone row's pipelined decode off
    (that cost the text path's 4-13% decode speed), and the tokens must equal the serial step's."""
    from yunshu_engine.batch_runner import TokenMaskProcessor

    model = tiny_model()
    adapter = textlm.TextModelAdapter(model)
    ids = prompt(20)

    def decode(logprobs):
        d = make(adapter)
        r = request(adapter, ids, n=12)
        r.processors = [TokenMaskProcessor(suppress=[3, 4, 5, VOCAB - 1])]
        r.logprobs = logprobs  # a reporting row decodes serially
        d.add(r)
        tokens, ahead = [], 0
        while d.busy():
            tokens += [e.token for e in d.step()]
            ahead = max(ahead, d.ahead_steps)  # the idle step resets the counter
        return tokens, ahead

    serial, serial_ahead = decode(True)
    piped, piped_ahead = decode(False)
    assert serial_ahead == 0 and piped_ahead > 0
    assert piped == serial


def test_custom_logits_processors_apply_per_row_in_the_vllm_convention():
    """A caller's ``(token_ids, logits) -> logits`` processor (python API) shapes only its own row: it sees the
    whole token history as a list, and a row with another processor or none is untouched (solo == concurrent)."""
    from yunshu_engine.batch_runner import CustomLogitsProcessor

    model = tiny_model()
    adapter = textlm.TextModelAdapter(model)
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

    lm = tiny_model()
    assert generic._probe_vocab(lm) == VOCAB - 1
    assert generic.measure_prefill_workspace(lm, step=64) is not None
