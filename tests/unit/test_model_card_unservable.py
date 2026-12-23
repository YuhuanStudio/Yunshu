"""A model that cannot do a job is not listed as one that can (B-098)."""

from __future__ import annotations

import json

import pytest

from yunshu_cli._client import pick_model
from yunshu_engine.model_card import build_model_card


def _checkpoint(root, name, config):
    d = root / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config))
    (d / "model.safetensors").write_bytes(b"0")
    return d


@pytest.mark.parametrize(
    ("name", "config", "kind"),
    [
        (
            "Qwen3-DFlash",
            {"model_type": "qwen3", "architectures": ["DFlash2DraftModel"]},
            "drafter",
        ),
        ("gemma-4-assistant", {"model_type": "gemma4_unified_assistant"}, "drafter"),
        (
            "bert-mlm",
            {"model_type": "bert", "architectures": ["BertForMaskedLM"]},
            "encoder",
        ),
        ("Wan2.2-VAE", {"model_type": "wan_vae"}, "encoder"),
        ("DA3NESTED-GIANT-LARGE", {"model_name": "depth_anything_3"}, "encoder"),
        (
            "chat-model",
            {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]},
            "chat",
        ),
    ],
)
def test_the_card_kind_says_what_it_can_do(tmp_path, name, config, kind):
    card = build_model_card(_checkpoint(tmp_path, name, config))
    assert card.kind == kind
    if kind != "chat":
        listed = [
            {"id": name, "yunshu": {"kind": card.kind}},
            {"id": "x", "yunshu": {"kind": "vlm"}},
        ]
        assert pick_model(listed) == "x"
        assert pick_model(listed, [name], ("image",)) is None


def test_null_type_fields_do_not_hide_a_model(tmp_path):
    """The CSM checkpoint carries ``architectures: null``: it was dropped from the list with a traceback."""
    from yunshu_engine.model_discovery import detect_model_type

    d = tmp_path / "csm-1b-8bit"
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "sesame", "architectures": null}')
    assert detect_model_type(d)
    (d / "config.json").write_text('{"model_type": null, "architectures": null}')
    assert detect_model_type(d)
