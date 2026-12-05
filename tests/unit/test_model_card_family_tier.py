"""The console's tier and family name come from the family the architecture declares, not from the checkpoint's file name."""

import json
from pathlib import Path

from yunshu_engine import model_card


def _config(model_type, text):
    return {
        "model_type": model_type,
        "text_config": {"model_type": f"{model_type}_text", **text},
    }


Q27B = {"num_hidden_layers": 64, "full_attention_interval": 4, "hidden_size": 5120}
Q9B = {"num_hidden_layers": 32, "full_attention_interval": 4, "hidden_size": 4096}


def test_qwen4_moe_is_the_qwen4_family_first_tier():
    config = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "qwen4_moe_config.json").read_text()
    )
    got = model_card._support("vlm", Path("/models/whatever"), config)
    assert got["tier"] == "first_tier" and got["family"] == "Qwen4"


def test_the_preview_is_the_same_family():
    got = model_card._support("vlm", Path("/models/x"), _config("qwen4_exp", {}))
    assert (got["tier"], got["family"]) == ("first_tier", "Qwen4")


def test_a_renamed_27b_is_first_tier_from_its_shape_not_its_name():
    got = model_card._support(
        "vlm", Path("/models/my-renamed-checkpoint"), _config("qwen3_5", Q27B)
    )
    assert (got["tier"], got["family"]) == ("first_tier", "Qwen3.5")


def test_other_qwen35_sizes_are_the_tuned_family_whatever_they_are_called():
    got = model_card._support(
        "vlm", Path("/models/Qwen3.8-27B-lookalike"), _config("qwen3_5", Q9B)
    )
    assert (got["tier"], got["family"]) == ("tuned_family", "Qwen3.5")
    assert got["label"] == "Tuned Qwen3.5 family"


def test_a_file_name_alone_no_longer_makes_a_checkpoint_first_tier():
    got = model_card._support(
        "chat", Path("/models/flash-next-and-qwen3.8-27b"), {"model_type": "llama"}
    )
    assert got["tier"] == "generic_text" and "family" not in got
