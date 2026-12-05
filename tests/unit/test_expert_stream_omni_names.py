"""An omni checkpoint's Talker has routed experts under the same layer numbers as the Thinker: only the Thinker streams."""

from yunshu_engine import expert_stream as es

THINKER = "thinker.language_model.model.layers.19.mlp.switch_mlp.down_proj.biases"
TALKER = "talker.model.layers.19.mlp.switch_mlp.down_proj.biases"


def test_the_thinker_experts_stream_and_the_talker_experts_do_not():
    assert es._expert_key(THINKER) == (19, "down_proj", "biases")
    assert es._expert_key(TALKER) is None
    assert (
        es._expert_key("talker.code_predictor.layers.3.mlp.switch_mlp.up_proj.weight")
        is None
    )
    assert es.streams_name("thinker.language_model.model.layers.19.mlp")
    assert not es.streams_name("talker.model.layers.19.mlp")


def test_draft_head_experts_still_stay_resident():
    assert es._expert_key("mtp.layers.0.mlp.switch_mlp.gate_proj.weight") is None
    assert (
        es._expert_key(
            "language_model.model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight"
        )
        is None
    )
    assert es._expert_key("model.layers.2.mlp.switch_mlp.gate_proj.weight") == (
        2,
        "gate_proj",
        "weight",
    )
