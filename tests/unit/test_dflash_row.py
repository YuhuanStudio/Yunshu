"""DFlash speculator on the generic layer: config conversion, draft-vocab mapping, full hyper-connection taps."""

from __future__ import annotations

import json

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_vlm")

from yunshu_engine.kernels import hc_tap  # noqa: E402
from yunshu_engine.round_driver import dflash_row  # noqa: E402

HID, INTER, LAYERS, HEADS, KV, HD, VOCAB, DVOCAB, HC, BLOCK = (
    16,
    32,
    2,
    2,
    1,
    8,
    50,
    20,
    2,
    4,
)
TAPS = [0, 2]


def _cfg() -> dict:
    return {
        "speculators_model_type": "dflash",
        "aux_hidden_state_layer_ids": TAPS,
        "block_size": BLOCK,
        "draft_vocab_size": DVOCAB,
        "mask_token_id": 1,
        "sliding_window_non_causal": False,
        "transformer_layer_config": {
            "hidden_size": HID,
            "intermediate_size": INTER,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV,
            "head_dim": HD,
            "vocab_size": VOCAB,
            "max_position_embeddings": 1024,
            "hc_mult": HC,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
            "layer_types": ["sliding_attention"] * LAYERS,
            "sliding_window": 64,
        },
    }


def _write(tmp_path):
    from mlx_vlm.speculative.drafters.qwen3_dflash import DFlashDraftModel, ModelConfig

    cfg = _cfg()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    model = DFlashDraftModel(ModelConfig.from_dict(dflash_row.draft_config_dict(cfg)))
    model.fc = nn.Linear(len(TAPS) * HC * HID, HID, bias=False)
    model.embed_tokens = nn.Embedding(VOCAB, HID)
    model.lm_head = nn.Linear(HID, DVOCAB, bias=False)
    from mlx.utils import tree_flatten

    weights = dict(tree_flatten(model.parameters()))
    # draft token i is target token 2 * i + 3 (offset convention: target = i + d2t[i])
    d2t = mx.arange(DVOCAB, dtype=mx.int64) + 3
    t2d = mx.zeros((VOCAB,), dtype=mx.bool_)
    weights["d2t"] = d2t
    weights["t2d"] = t2d
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)


class _Block(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def __call__(self, h: mx.array) -> mx.array:
        return h * self.scale


class _Inner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [_Block(1.0 + i) for i in range(3)]


class _LM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _Inner()

    def __call__(self, h: mx.array) -> mx.array:
        for layer in self.model.layers:
            h = layer(h)
        return h


def test_detects_only_a_speculators_dflash_checkpoint(tmp_path):
    assert dflash_row.detect(str(tmp_path)) is None
    _write(tmp_path)
    assert dflash_row.detect(str(tmp_path)) is not None


def test_config_conversion_reads_the_nested_layer_config():
    flat = dflash_row.draft_config_dict(_cfg())
    assert (
        flat["hidden_size"] == HID
        and flat["target_layer_ids"] == TAPS
        and flat["mask_token_id"] == 1
    )
    assert (
        flat["is_causal"] is True
        and flat["sliding_window"] == 64
        and flat["block_size"] == BLOCK
    )


def test_hc_tap_records_the_whole_stream_of_the_tapped_layers_only():
    lm = _LM()
    hc_tap.install(lm, [0, 2])
    h = mx.ones((1, 3, HC, HID))
    out = lm(h)
    rows = hc_tap.take([0, 2])
    assert rows is not None and rows.shape == (1, 3, 2 * HC * HID)
    assert mx.allclose(
        rows[..., : HC * HID], mx.full((1, 3, HC * HID), 1.0)
    )  # layer 0 output = 1 * h
    assert mx.allclose(out, mx.full(out.shape, 6.0))  # 1 * 2 * 3
    assert hc_tap.take([0, 2]) is None  # consumed
    hc_tap.install(lm, [0, 2])  # idempotent
    assert type(lm.model.layers[0]).__mro__[1] is hc_tap._TapMixin


def test_head_loads_and_proposes_target_tokens_through_the_draft_vocab_map(tmp_path):
    _write(tmp_path)
    lm = _LM()
    head = dflash_row.DFlashHead.load(str(tmp_path), lm)
    assert head.taps == tuple(TAPS) and head.block == BLOCK
    assert head.target_ids.tolist() == [i + (i + 3) for i in range(DVOCAB)]
    drafter = dflash_row.DFlashDrafter(head)
    assert drafter.tap_full and drafter.taps == head.taps
    assert drafter._propose([5, 6, 7], 3) == []  # nothing absorbed yet: no proposal
    drafter.absorb(mx.random.normal((4, len(TAPS) * HC * HID)))
    drafts = drafter._propose([5, 6, 7], 3)
    assert len(drafts) == 3
    allowed = set(head.target_ids.tolist())
    assert all(t in allowed for t in drafts)
    drafter.absorb(mx.random.normal((2, len(TAPS) * HC * HID)))
    assert (
        len(drafter._propose([5, 6, 7, 9], 2)) == 2
    )  # the ring carries across proposals


def test_a_mismatched_checkpoint_is_refused(tmp_path):
    _write(tmp_path)
    weights = mx.load(str(tmp_path / "model.safetensors"))
    weights.pop("norm.weight")
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    with pytest.raises(ValueError, match="does not match"):
        dflash_row.DFlashHead.load(str(tmp_path), _LM())
