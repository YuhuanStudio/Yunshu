"""a grounded sampling-param-validation hunt found the four request models
well-hardened, with two cross-layer/cross-endpoint inconsistencies fixed here:

- xtc_threshold: all 4 routers declared Field(le=1.0), but the engine hard-requires
  [0, 0.5] (raises ValueError deep in the GPU sampler) → a request with xtc_probability>0
  and xtc_threshold in (0.5, 1.0] passed Pydantic then 500'd instead of a clean 422.
  Tightened all 4 to le=0.5.
- `seed` was bounded to the signed 64-bit range on some of the four request models and unbounded
  on others, so the same value was a 400 on one endpoint and an error inside the generation step
  on another. All four now reduce it to the 64-bit width the sampler keys on.

(The /batch raw-dict path HIGH and image-cancel MEDIUM from the same hunt round are
separate passes.)
"""

from __future__ import annotations

import pydantic
import pytest

from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
from yunshu_gateway.wire.parsers.completions import CompletionRequest
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.responses import ResponsesRequest


def test_xtc_threshold_rejected_above_half_all_endpoints():
    # > 0.5 must now be a validation error (was accepted → engine 500)
    with pytest.raises(pydantic.ValidationError):
        ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], xtc_threshold=0.8
        )
    with pytest.raises(pydantic.ValidationError):
        CompletionRequest(model="m", prompt="hi", xtc_threshold=0.8)
    with pytest.raises(pydantic.ValidationError):
        ResponsesRequest(model="m", input="hi", xtc_threshold=0.8)
    with pytest.raises(pydantic.ValidationError):
        AnthropicMessagesRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
            xtc_threshold=0.8,
        )


def test_xtc_threshold_half_still_allowed():
    # exactly 0.5 is the engine's upper bound — must remain valid
    assert (
        CompletionRequest(model="m", prompt="hi", xtc_threshold=0.5).xtc_threshold
        == 0.5
    )


def test_every_request_model_folds_the_seed_the_same_way():
    # a seed wider than 64 bits, or negative, is accepted and reduced to the width the sampler
    # keys on — all four request models do it identically (two spellings of one value agree)
    for model in (
        ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], seed=2**200
        ),
        CompletionRequest(model="m", prompt="hi", seed=2**200),
        ResponsesRequest(model="m", input="hi", seed=2**200),
        AnthropicMessagesRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
            seed=2**200,
        ),
    ):
        assert model.seed == 2**200 & 0xFFFFFFFFFFFFFFFF
    assert (
        CompletionRequest(model="m", prompt="hi", seed=-(2**64) + 12345).seed == 12345
    )
    # in-range is untouched, and unset stays unset
    assert CompletionRequest(model="m", prompt="hi", seed=12345).seed == 12345
    assert CompletionRequest(model="m", prompt="hi").seed is None
