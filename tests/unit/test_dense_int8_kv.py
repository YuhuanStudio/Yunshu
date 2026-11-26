"""DenseBatch with int8 KV (YUNSHU_KV_PRECISION=int8, a lossy user option) on a tiny llama, on the GPU.

The int8 quantize and attention kernels are Metal-only, so this runs under gpuq on the real device and skips
elsewhere. Pinned: the logits stay close to the bf16 slots', and a row's int8 logits do not depend on which other
rows share the batch (solo == concurrent, bitwise); a cut-out cache keeps codes and scales."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

if not mx.metal.is_available():
    pytest.skip("int8 KV kernels need the Metal GPU", allow_module_level=True)

from tests.support.round_driver_dense_support import FEEDS, PROMPTS, tiny_dense  # noqa: E402
from tests.support.round_driver_textlm_support import prompt  # noqa: E402,F401
from yunshu_engine.round_driver import dense, textlm  # noqa: E402


@pytest.fixture(autouse=True)
def gpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(previous)


def _bf16_model():
    model = tiny_dense()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def _prefilled(model, ids):
    from types import SimpleNamespace

    lm = textlm.TextLM(model)
    cache = lm.make_cache()
    lm(mx.array(ids, dtype=mx.int32)[None], cache=cache)
    mx.eval([c.keys for c in cache])
    return SimpleNamespace(cache=cache, n=len(ids), slot=None, generated=0)


def _logits(model, wanted, kv_format, steps=6):
    batch = dense.DenseBatch(textlm.TextLM(model), kv_format)
    rows = {r: _prefilled(model, PROMPTS[r]) for r in wanted}
    batch.join(list(rows.values()))
    out = {r: [] for r in wanted}
    for step in range(steps):
        tokens = mx.array([FEEDS[r][step] for r in wanted], dtype=mx.int32)
        logits = batch.forward([1] * len(wanted), tokens)
        mx.eval(logits)
        for b, r in enumerate(wanted):
            out[r].append(logits[b].astype(mx.float32))
        batch.commit([1] * len(wanted))
    return out, batch


def test_int8_logits_stay_close_to_bf16():
    model = _bf16_model()
    ref, _ = _logits(model, list(PROMPTS), "bf16")
    got, _ = _logits(model, list(PROMPTS), "int8")
    for r in PROMPTS:
        for step in range(6):
            p = mx.softmax(ref[r][step], axis=-1)
            kld = float(
                mx.sum(
                    p * (mx.log(p) - mx.log(mx.softmax(got[r][step], axis=-1)))
                ).item()
            )
            assert kld < 5e-2, (r, step, kld)


def test_int8_rows_do_not_depend_on_who_shares_the_batch():
    model = _bf16_model()
    together, _ = _logits(model, list(PROMPTS), "int8")
    for r in PROMPTS:
        solo, _ = _logits(model, [r], "int8")
        for step in range(6):
            assert mx.array_equal(solo[r][step], together[r][step]).item(), (r, step)


def test_a_cut_out_int8_row_keeps_codes_and_scales():
    model = _bf16_model()
    batch = dense.DenseBatch(textlm.TextLM(model), "int8")
    row = _prefilled(model, PROMPTS[0])
    batch.join([row])
    batch.cut_out(row)
    c = row.cache[0]
    assert c.keys.dtype == mx.int8 and c.k_scales is not None
    assert c.offset == row.n


def test_the_generic_layer_holds_int8_kv_and_rows_stay_independent():
    """The generic layer (the model's own forward per row) stores int8 codes + scales and gives the model bf16;
    a row's tokens do not depend on the rows beside it, and the first token (prefill, bf16) equals the bf16 run."""
    from tests.support.round_driver_textlm_support import make as make_generic  # noqa: E402,F401
    from tests.support.round_driver_textlm_support import request, run  # noqa: E402,F401
    from yunshu_engine.arch import registry
    from yunshu_engine.kernels.int8_kv import DequantKVCache
    from yunshu_engine.round_driver import driver as drv
    from yunshu_engine.round_driver.composed import ComposedLayer
    from yunshu_engine.round_driver.layer import language_model

    model = _bf16_model()
    adapter = textlm.TextModelAdapter(model)

    def make_int8():
        return drv.RoundDriver(
            adapter,
            layer=ComposedLayer(registry.adapter("generic"), language_model(adapter)),
            stop_tokens=set(),
            chunk=8,
            apc=None,
            kv_format="int8",
        )

    a, b = PROMPTS[0], PROMPTS[1]
    solo_a = run(make_int8(), [request(adapter, a, n=8, handle="a")])["a"]
    together = run(
        make_int8(),
        [request(adapter, a, n=8, handle="a"), request(adapter, b, n=8, handle="b")],
    )
    assert together["a"] == solo_a
    bf16 = run(make_generic(adapter), [request(adapter, a, n=8, handle="a")])["a"]
    assert solo_a[0] == bf16[0]
    d = make_int8()
    d.add(request(adapter, a, n=8, handle="a"))
    for _ in range(40):
        d.step()
        if d.batch.rows:
            break
    assert all(isinstance(c, DequantKVCache) for c in d.batch.rows[0].cache)
