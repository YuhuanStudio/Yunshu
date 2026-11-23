"""split_attn: a sliding-window span's keys start on an absolute 64-position boundary whatever cut produced the span."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.kernels import gdn_prefill, split_attn


@pytest.fixture(autouse=True)
def _generic_split_engaged(monkeypatch):
    """The generic layer enters the prefill scope only after its split install enabled split mode."""
    monkeypatch.setattr(gdn_prefill, "split_enabled", lambda: True)


def _call(wrapper, rows, window, offset_before, seen):
    """One span of ``rows`` queries after ``offset_before`` positions, over a rotating cache of ``window`` keys."""
    offset = offset_before + rows
    held = min(offset, window - 1 + rows)
    cache = SimpleNamespace(offset=offset, max_size=window)
    q = mx.zeros((1, 2, rows, 4))
    k = mx.zeros((1, 2, held, 4))
    mask = mx.ones((rows, held), dtype=mx.bool_)
    wrapper(q, k, k, cache, 1.0, mask, None)
    return offset, seen[-1]


@pytest.fixture
def wrapper():
    seen: list = []

    def original(q, k, v, cache, scale, mask, sinks=None):
        seen.append(
            {
                "keys": int(k.shape[2]),
                "values": int(v.shape[2]),
                "mask": getattr(mask, "shape", mask),
                "front": mask,
            }
        )
        return q

    for key in split_attn.CALLS:
        split_attn.CALLS[key] = 0
    w = split_attn.aligned_sdpa(original)
    w.seen = seen
    return w


@pytest.mark.parametrize("window", [128, 512])
@pytest.mark.parametrize("offset_before", [0, 64, 192, 1024, 1536, 2048])
@pytest.mark.parametrize("rows", [64, 128, 320])
def test_the_first_key_sits_on_a_64_boundary(wrapper, window, offset_before, rows):
    with gdn_prefill.prefill_scope():
        offset, got = _call(wrapper, rows, window, offset_before, wrapper.seen)
    assert (offset - got["keys"]) % 64 == 0 and got["values"] == got["keys"]
    assert tuple(got["mask"]) == (rows, got["keys"])


def test_the_added_columns_are_masked_and_the_rest_is_untouched(wrapper):
    with gdn_prefill.prefill_scope():
        _call(
            wrapper, 64, 512, 1024, wrapper.seen
        )  # held = 511 + 64 = 575 -> 1088 - 575 = 513 -> pad 1
    got = wrapper.seen[-1]
    assert got["keys"] == 576
    assert not bool(got["front"][:, :1].any()) and bool(got["front"][:, 1:].all())


def test_outside_a_prefill_scope_and_for_short_spans_the_call_is_untouched(wrapper):
    _call(wrapper, 64, 512, 1024, wrapper.seen)
    with gdn_prefill.prefill_scope():
        _call(wrapper, 8, 512, 1024, wrapper.seen)
    assert [s["keys"] for s in wrapper.seen] == [575, 519]
    assert sum(split_attn.CALLS.values()) == 0


def test_a_layer_without_its_own_cache_assumes_a_boundary_start(wrapper):
    q = mx.zeros((1, 2, 64, 4))
    k = mx.zeros((1, 2, 64 + 511, 4))
    mask = mx.ones((64, 575), dtype=mx.bool_)
    with gdn_prefill.prefill_scope():
        wrapper(q, k, k, None, 1.0, mask, None)
    assert wrapper.seen[-1]["keys"] == 576


def test_a_full_cache_and_a_string_mask_need_no_padding(wrapper):
    full = SimpleNamespace(offset=1088)
    q = mx.zeros((1, 2, 64, 4))
    k = mx.zeros((1, 2, 1088, 4))
    with gdn_prefill.prefill_scope():
        wrapper(q, k, k, full, 1.0, mx.ones((64, 1088), dtype=mx.bool_), None)
        wrapper(q, k, k, None, 1.0, "causal", None)
    assert [s["keys"] for s in wrapper.seen] == [
        1088,
        1088,
    ]  # no key was added to either call
    assert split_attn.CALLS["direct"] == 2 and split_attn.CALLS["padded"] == 0


def test_spans_run_the_fused_kernel_and_restore_the_stock_call(monkeypatch):
    seen = []

    def fake(q, k, v, **kwargs):
        seen.append(kwargs.get("force_fused"))
        if (
            kwargs.get("force_fused") and k.shape[2] == 7
        ):  # no fused kernel for this shape
            raise ValueError("no fused kernel")
        return q

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", fake)
    for key in split_attn.CALLS:
        split_attn.CALLS[key] = 0
    x = mx.zeros((1, 1, 2, 4))
    with split_attn.forced_fused():
        mx.fast.scaled_dot_product_attention(x, x, x)
        mx.fast.scaled_dot_product_attention(x, mx.zeros((1, 1, 7, 4)), x)
    assert seen == [True, True, None]  # the declined shape retried without the flag
    assert mx.fast.scaled_dot_product_attention is fake
    assert split_attn.CALLS["fused"] == 1 and split_attn.CALLS["unfused"] == 1


def test_a_prefill_span_goes_through_forced_fused(monkeypatch):
    flags = []

    def fake(q, k, v, **kwargs):
        flags.append(kwargs.get("force_fused"))
        return q

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", fake)

    def original(q, k, v, cache, scale, mask, sinks=None):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

    w = split_attn.aligned_sdpa(original)
    q = mx.zeros((1, 2, 64, 4))
    mask = mx.ones((64, 64), dtype=mx.bool_)
    with gdn_prefill.prefill_scope():
        w(q, mx.zeros((1, 2, 64, 4)), mx.zeros((1, 2, 64, 4)), None, 1.0, mask)
    w(
        q, mx.zeros((1, 2, 64, 4)), mx.zeros((1, 2, 64, 4)), None, 1.0, mask
    )  # decode: stock
    assert flags == [True, None]


def test_a_causal_string_span_also_runs_fused(monkeypatch):
    flags = []

    def fake(q, k, v, **kwargs):
        flags.append(kwargs.get("force_fused"))
        return q

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", fake)

    def original(q, k, v, cache, scale, mask, sinks=None):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

    w = split_attn.aligned_sdpa(original)
    x = mx.zeros((1, 2, 64, 4))
    with gdn_prefill.prefill_scope():
        w(x, x, x, None, 1.0, "causal")
        w(mx.zeros((1, 2, 8, 4)), x, x, None, 1.0, "causal")  # a tail: stock
    assert flags == [True, None]
