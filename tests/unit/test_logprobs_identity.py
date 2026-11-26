"""Asking for logprobs must never change the tokens (GS-LP1).

The same request on the same driver, once without and once with ``logprobs``, emits the same tokens: on the plain
row path, the keyed (seeded sampling) path, the DFlash verify path (packed ``tree_target_rows``), the generic layer
and the dense layer. The sampler used to cast logits to float32 only when logprobs were requested, which flips a
bf16 near-tie: the token is drawn from the logits as they are, and float32 belongs to the reported logprobs only.
The logprobs-off tokens of the tiny Qwen3.5 target are pinned (golden, taken before the fix) so the fix does not
move what ordinary requests produce.
"""

import json
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.round_driver_dflash_support import (  # noqa: E402,F401
    _run,
    restore_probe_lane_mode,
    target,
)

PROMPT = list(
    range(10, 47)
)  # a bf16 near-tie shows at generated index 13 on the tiny target (plain decode)
GOLDEN = json.loads(
    (Path(__file__).parent / "golden" / "logprobs_off_tokens.json").read_text()
)["tokens"]
CONFIGS = {"plain": (False, False), "idle": (True, False), "spec": (True, True)}


def _tokens(out) -> list[int]:
    return [t for t, _ in out]


@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
@pytest.mark.parametrize(
    "name", list(CONFIGS), ids=["plain", "dflash-idle", "dflash-spec"]
)
def test_tokens_do_not_depend_on_logprobs(target, name, sampled):  # noqa: F811
    backend, draft = CONFIGS[name]
    off = _run(
        target,
        [PROMPT],
        draft=draft,
        backend=backend,
        sampled=sampled,
        logprobs=False,
        tokens=40,
    )[0][0]
    on = _run(
        target,
        [PROMPT],
        draft=draft,
        backend=backend,
        sampled=sampled,
        logprobs=True,
        tokens=40,
    )[0][0]
    assert _tokens(on) == _tokens(off)
    assert (
        _tokens(off) == GOLDEN[f"{name}-{'sampled' if sampled else 'greedy'}"]
    )  # logprobs-off output did not move
    assert all(
        lp is not None for _, lp in on
    )  # the logprob output is still produced when asked


@pytest.mark.parametrize("rows", [2, 4])
def test_packed_rows_tokens_do_not_depend_on_logprobs(target, rows):  # noqa: F811
    prompts = [list(range(4 + b, 25 + 7 * b)) for b in range(rows)]
    off = _run(target, prompts, draft=True, logprobs=False, tokens=24)[0]
    on = _run(target, prompts, draft=True, logprobs=True, tokens=24)[0]
    assert [_tokens(r) for r in on] == [_tokens(r) for r in off]
    from yunshu_verify.refcache import device_class

    device = device_class()
    key = f"packed-{rows}.{device}"
    if key not in GOLDEN:
        pytest.skip(
            f"no packed-row golden for device class {device!r} (entries: {sorted(k for k in GOLDEN if k.startswith('packed-'))})"
        )
    assert [_tokens(r) for r in off] == GOLDEN[key]


# ── the generic and the dense layer (tiny non-Qwen3.5 models, bf16 logits) ──────────────────────────────────


def _bf16_generic_lm():
    from tests.support.round_driver_generic_support import TinyLM, _Out

    class Bf16LM(TinyLM):
        def __call__(self, *args, **kwargs):
            out = super().__call__(*args, **kwargs)
            hidden = getattr(out, "hidden_states", None)
            new = _Out(
                (out.logits * 0.1).astype(mx.bfloat16)
            )  # small logit gaps: near-ties after the bf16 normalisation
            if hidden is not None:
                new.hidden_states = hidden
            return new

    return Bf16LM(3)


def _decode_generic(logprobs: bool, sampled: bool) -> list[list[int]]:
    from tests.support import round_driver_generic_support as g

    lm = _bf16_generic_lm()
    d = g.make(lm)
    reqs = []
    for i, salt in enumerate((1, 2, 3)):
        ids = g.prompt(14 + 3 * i, salt=salt)
        sampling = g._params(seed=11 + i) if sampled else None
        reqs.append(
            g.request(
                lm,
                ids,
                n=48,
                handle=f"r{i}",
                sampling=sampling,
                logprobs=logprobs,
                top_logprobs=2,
            )
        )
    out = g.run(d, reqs)
    return [g.tokens(out, f"r{i}") for i in range(3)]


@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_generic_layer_tokens_do_not_depend_on_logprobs(sampled):
    assert _decode_generic(True, sampled) == _decode_generic(False, sampled)


def _decode_dense(dense_layer: bool, logprobs: bool, sampled: bool) -> list[list[int]]:
    from tests.support import round_driver_dense_support as dn
    from yunshu_engine.round_driver import driver as drv
    from yunshu_engine.round_driver import textlm

    model = dn.tiny_dense()
    model.model.norm.weight = (
        model.model.norm.weight * 0.1
    )  # small logit gaps: near-ties after the bf16 normalisation
    model.set_dtype(mx.bfloat16)
    adapter = textlm.TextModelAdapter(model)
    d = dn.make(adapter, dense_layer)
    out: dict = {}
    for i, salt in enumerate((1, 2)):
        ids = dn.prompt(12 + 4 * i, salt=salt)
        feats = adapter.get_input_embeddings(
            mx.array(ids, dtype=mx.int32)[None], None, mask=None
        )
        sampling = None
        if sampled:
            from tests.support.round_driver_generic_support import _params

            sampling = _params(seed=5 + i)
        d.add(
            drv.Request(
                ids,
                40,
                handle=i,
                prompt_kwargs=feats.to_dict(),
                draft=False,
                sampling=sampling,
                logprobs=logprobs,
                top_logprobs=2,
            )
        )
    steps = 0
    while d.busy():
        for e in d.step():
            out.setdefault(e.handle, []).append(e.token)
        steps += 1
        assert steps < 400
    return [out[0], out[1]]


@pytest.mark.parametrize("dense_layer", [False, True], ids=["generic", "dense"])
@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_text_layers_tokens_do_not_depend_on_logprobs(dense_layer, sampled):
    pytest.importorskip("mlx_lm")
    assert _decode_dense(dense_layer, True, sampled) == _decode_dense(
        dense_layer, False, sampled
    )
