"""Regressions from the captured tiny smoke, evaluated on CPU."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.message_adapter import adapt_messages


@pytest.mark.parametrize("model_name", ["/tmp/tiny-q4-mtp", "Qwen3.8-27B"])
def test_renamed_checkpoint_keeps_later_instructions_in_place_without_mutation(
    model_name,
):
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "system", "content": "reminder"},
        {"role": "developer", "content": [{"type": "text", "text": "policy"}]},
    ]
    out = adapt_messages(messages, model_name)
    note = "<system-reminder>\nreminder\n\npolicy\n</system-reminder>"
    assert out == [{"role": "user", "content": f"hello\n\n{note}"}]
    assert messages[0]["content"] == "hello"
    assert messages[2]["role"] == "developer"


def test_fp32_round_attention_preserves_dtype_and_causal_prefix():
    from yunshu_engine.round_driver.batch import KVPlan, Slots, attend

    with mx.stream(mx.cpu):
        q = mx.ones((1, 1, 2, 256), dtype=mx.float32)
        k = mx.ones((1, 1, 2, 256), dtype=mx.float32)
        v = mx.broadcast_to(mx.array([2.0, 6.0])[None, None, :, None], (1, 1, 2, 256))
        at = SimpleNamespace(
            q_proj=lambda x: x,
            k_proj=lambda x: x,
            v_proj=lambda x: x,
            _prepare_projected_qkv=lambda *a: (q, k, v, mx.zeros((1, 2, 256)), None),
            scale=0.5,
            o_proj=lambda x: x,
        )
        slots = Slots(1)
        slot = slots.alloc()
        slots.reserve(2)
        out = attend(at, mx.zeros((1, 2, 256)), slots, 0, KVPlan.make([slot], [0], 2))
        assert out.dtype == mx.float32
        assert out.tolist() == [[[1.0] * 256, [2.0] * 256]]


@pytest.mark.parametrize(
    "model", ["DeepSeek-V4", "Phi-4", "Llama-3.1", "InternVL3", "GLM-4", "command-r"]
)
def test_system_first_families_receive_one_instruction_block(model):
    source = [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "task"},
        {"role": "system", "content": "reminder"},
        {"role": "developer", "content": "policy"},
    ]
    out = adapt_messages(source, model)
    assert [m["role"] for m in out] == ["system", "user"]
    assert out[0]["content"] == "base"
    note = "<system-reminder>\nreminder\n\npolicy\n</system-reminder>"
    assert out[1]["content"] == f"task\n\n{note}"
    assert source[2]["role"] == "system" and source[3]["role"] == "developer"
