"""B-409: model prompt features survive runner handoff and a cached-prefix suffix."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.support.driver_layers import layer
from tests.support.round_driver_generic_support import TinyLM
from yunshu_engine.apc_manager import YunshuAPCManager
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.round_driver.driver import Request, RoundDriver


class FeatureLM(TinyLM):
    """A tiny upstream forward which really uses each supported feature layout."""

    def __init__(self):
        super().__init__(seed=17)
        self.calls = []
        self.prefix = None

    def __call__(self, inputs, inputs_embeds=None, cache=None, **kwargs):
        n, start = int(inputs.shape[1]), int(cache[0].offset)
        deep = kwargs.pop("deepstack_visual_embeds")
        visual = kwargs.pop("visual_pos_masks")
        per_layer = kwargs.pop("per_layer_inputs")
        cross = kwargs.pop("cross_attention_states")
        cross_mask = kwargs.pop("cross_attention_mask")
        full_rows = kwargs.pop("full_text_row_masked_out_mask")
        assert per_layer.shape == inputs_embeds.shape
        assert visual.shape == (1, n)
        assert all(d.shape[0] == int(visual.sum().item()) for d in deep)
        # Cross-attention states and masks are not prompt-token embeddings.
        # The model indexes their text-query axis from the cache position.
        assert cross.shape == (1, 3, 32)
        assert cross_mask.shape == (1, 1, 8, 3)
        assert full_rows.shape == (1, 1, 8, 1)
        bias = mx.zeros_like(inputs_embeds)
        at = 0
        for i, active in enumerate(visual[0].tolist()):
            if active:
                bias[:, i] = deep[0][at] + deep[1][at]
                at += 1
        mask = cross_mask[:, 0, start : start + n]
        attended = mask @ cross / 3
        bias = bias + attended * full_rows[:, 0, start : start + n]
        self.calls.append((start, n, sorted(kwargs)))
        out = super().__call__(
            inputs,
            inputs_embeds=inputs_embeds + per_layer + bias,
            cache=cache,
            **kwargs,
        )
        if start == 0 and n == 4:
            self.prefix = [
                type(c).from_state(list(c.state), c.meta_state) for c in cache
            ]
        return out


def _features(lm, ids):
    visual = mx.array([[False, True, True, False, True, True, True, False]])
    return {
        "inputs_embeds": lm.embed(mx.array([ids])),
        "visual_pos_masks": visual,
        "deepstack_visual_embeds": [
            mx.arange(5 * 32).reshape(5, 32).astype(mx.float32) / 1024,
            mx.full((5, 32), 0.1),
        ],
        "per_layer_inputs": mx.arange(8 * 32).reshape(1, 8, 32).astype(mx.float32)
        / 2048,
        "cross_attention_states": mx.arange(3 * 32).reshape(1, 3, 32).astype(mx.float32)
        / 256,
        "cross_attention_mask": mx.ones((1, 1, 8, 3)),
        "full_text_row_masked_out_mask": mx.ones((1, 1, 8, 1)),
    }


def _manager():
    m = YunshuAPCManager(num_blocks=8, block_size=16, overrides={"memory_max_gb": 1})
    m._memory_headroom = lambda: 64 << 30
    return m


def _driver(lm, manager=None):
    driver = RoundDriver(
        lm, layer=layer("generic", lm), chunk=4, apc=manager, stop_tokens=set()
    )
    driver.idle_budget = 4  # preserve a first-span checkpoint before the suffix
    return driver


def _request(runner, ids, features, handle):
    job = SimpleNamespace(prompt_kwargs=features, ids=ids)
    kwargs = runner._generic_request(job)
    assert kwargs["prompt_kwargs"] is features
    return Request(ids, 1, handle=handle, logprobs=True, cache_store=False, **kwargs)


def test_runner_features_are_consumed_on_cold_and_cached_suffix_prefill():
    lm = FeatureLM()
    ids = [1, 9, 9, 2, 9, 9, 9, 3]
    features = _features(lm, ids)
    runner = BatchRunner(object(), object(), apc_manager=None)
    cold = _driver(lm)
    cold.add(_request(runner, ids, features, "cold"))
    cold_events = cold.step()
    prefix = lm.prefix
    assert prefix is not None and all(c.offset == 4 for c in prefix)
    while cold.busy():
        cold_events += cold.step()
    assert [(start, n) for start, n, _ in lm.calls] == [(0, 4), (4, 3), (7, 1)]
    lm.calls.clear()
    manager = _manager()
    warm = _driver(lm, manager)
    manager.coordinator(lm).offer_standing(
        ids[:4], prefix, extra_hash=warm.apc_salt(0, False, False)
    )
    try:
        assert warm.add(_request(runner, ids, features, "warm")) == 4
        warm_events = []
        while warm.busy():
            warm_events += warm.step()
        assert [(start, n) for start, n, _ in lm.calls] == [(4, 3), (7, 1)]
        assert len(cold_events) == len(warm_events) == 1
        assert cold_events[0].token == warm_events[0].token
        assert cold_events[0].logprob == warm_events[0].logprob
    finally:
        warm.remove("warm")
        manager.close()


@pytest.mark.parametrize("field", sorted(BatchRunner._MEDIA_KWARGS_FEATURES))
def test_packed_prompt_refuses_every_uncarried_feature_by_name(field):
    runner = BatchRunner(object(), object(), apc_manager=None)
    kwargs = {"inputs_embeds": mx.zeros((1, 2, 4)), field: mx.ones((1, 2, 4))}
    with pytest.raises(ValueError, match=field):
        runner._media_request(SimpleNamespace(prompt_kwargs=kwargs))


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen4_exp"])
def test_uncarried_features_name_the_packed_model_family(model_type):
    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    runner = BatchRunner(model, object(), apc_manager=None)
    kwargs = {
        "inputs_embeds": mx.zeros((1, 2, 4)),
        "per_layer_inputs": mx.ones((1, 2, 4)),
    }
    with pytest.raises(ValueError, match=model_type):
        runner._media_request(SimpleNamespace(prompt_kwargs=kwargs))
