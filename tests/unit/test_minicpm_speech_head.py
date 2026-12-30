"""The release speech-head layout, condition and bounded decode on a tiny real Llama."""

import json

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_vlm.models.minicpmo.tts import TTSSamplingParams

from yunshu_engine.arch.minicpm_o.speech import SpeechHead

RAW = dict(
    condition_type="tokens_and_hidden_merge",
    llm_dim=8,
    llm_hidden_size=8,
    llm_intermediate_size=8,
    hidden_size=8,
    intermediate_size=16,
    num_attention_heads=2,
    num_key_value_heads=1,
    num_hidden_layers=1,
    num_audio_tokens=16,
    num_text_tokens=300,
    backbone_vocab_size=16,
    audio_bos_token_id=298,
    text_eos_token_id=299,
)


def test_tiny_head_condition_equals_projected_normalized_hidden_plus_words():
    mx.random.seed(207)
    head = SpeechHead(RAW)
    ids = mx.array([10, 20])
    hidden = mx.arange(16, dtype=mx.float32).reshape(2, 8) / 100
    condition = head.condition(ids, hidden)
    projected = np.array(head.tts.projector_semantic(hidden))
    projected /= np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-12)
    expected = np.concatenate(
        [
            np.array(head.tts.emb_text(ids)) + projected,
            np.array(head.tts.emb_text(mx.array([299, 298]))),
        ]
    )[None]
    assert np.allclose(np.array(condition), expected, atol=1e-6)
    head.tts.head_code[0].weight = mx.zeros_like(head.tts.head_code[0].weight)
    assert (
        list(head.tokens(condition, TTSSamplingParams(temperature=0), limit=5))
        == [0] * 5
    )


def test_head_load_reads_only_shards_named_for_tts_in_the_index(tmp_path):
    import mlx.nn as nn

    head = SpeechHead(RAW)
    head.tts.model.embed_tokens = nn.Identity()
    weights = dict(tree_flatten(head.parameters()))
    mx.save_safetensors(str(tmp_path / "speech.safetensors"), weights)
    # A non-speech shard must never be opened, even if it cannot be parsed.
    (tmp_path / "text.safetensors").write_bytes(b"not speech weights")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    **dict.fromkeys(weights, "speech.safetensors"),
                    "language_model.x": "text.safetensors",
                },
            }
        )
    )
    loaded = SpeechHead.load(tmp_path, RAW)
    ids, hidden = mx.array([11]), mx.ones((1, 8))
    assert mx.array_equal(
        head.condition(ids, hidden), loaded.condition(ids, hidden)
    ).item()
