"""Shared helpers of test_round_driver_dense.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.driver_layers import layer  # noqa: E402
from tests.support.round_driver_textlm_support import prompt  # noqa: E402
from yunshu_engine.round_driver import driver as drv  # noqa: E402
from yunshu_engine.round_driver import (  # noqa: E402
    textlm,  # noqa: E402
)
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

# -- n-gram windows on the dense layer (GS-DENSE): rows draft in the slot buffers and equal the plain run -----------------
