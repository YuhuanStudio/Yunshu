"""The official release's model_type qwen4_moe is the Flash-Next architecture: family gates, module names, the loader's config."""

from yunshu_engine.arch.qwen4 import family as fam


def test_official_type_is_registered():
    assert fam.is_qwen4_family({"model_type": "qwen4_moe"})
    assert fam.is_qwen4_family(
        {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}
    )
    assert fam.is_qwen4_exact_type("qwen4_moe")
    assert not fam.is_qwen4_exact_type("qwen4_moe_text")


def test_module_names_follow_the_implementing_package():
    assert fam.module_of_type("qwen4_moe") == "qwen4_exp"
    assert fam.module_of_type("qwen4_exp") == "qwen4_exp"
    names = fam.qwen4_module_names("language")
    assert names == ("mlx_vlm.models.qwen4_exp.language",)
    assert fam.is_qwen4_module_name("mlx_vlm.models.qwen4_exp.language")


def test_architecture_name_of_the_release_is_recognised():
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_zzz",
    }
    assert fam.unregistered_qwen4_type(cfg) == "qwen4_zzz"
    cfg["model_type"] = "qwen4_moe"
    assert fam.unregistered_qwen4_type(cfg) is None


def test_loader_config_names_the_implementing_package():
    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

    hooks = Qwen4Hooks()
    cfg = {"model_type": "qwen4_moe", "x": 1}
    assert hooks.loader_config(cfg) == {"model_type": "qwen4_exp", "x": 1}
    # the checkpoint's own config is not rewritten
    assert cfg["model_type"] == "qwen4_moe"
    own = {"model_type": "qwen4_exp"}
    assert hooks.loader_config(own) is own


def test_probing_classifies_the_release_under_the_preview_package():
    from yunshu_engine.arch.formats import engine_kind

    assert engine_kind.remap("qwen4_moe") == "qwen4_exp"


def test_official_config_builds_through_the_stock_loader_classes():
    """The shipped Qwen4-35B-A3B config (quantization stripped) resolves to the qwen4_exp package and builds its dataclasses."""
    import json
    from pathlib import Path

    from mlx_vlm.utils import get_model_and_args

    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

    config = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "qwen4_moe_config.json").read_text()
    )
    module, _ = get_model_and_args(config=Qwen4Hooks().loader_config(config))
    assert module.__name__ == "mlx_vlm.models.qwen4_exp"
    args = module.ModelConfig.from_dict(config)
    text = args.text_config
    assert text.hc_lowrank == 256 and text.num_experts == 256
    assert text.layer_types.count("qwen_sparse_attention") == 10
    assert text.layer_types.count("linear_attention") == 30
    assert text.ple_layer_ids == [2]
    assert args.vision_config.depth == 27


def test_the_release_takes_the_mtp_head_without_claiming_the_previews_measurement(
    tmp_path, monkeypatch
):
    from yunshu_engine import spec_select

    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    cfg = {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}
    choice = spec_select.choose(
        cfg, spec_family=True, mtp_capable=True, models_dir=tmp_path
    )
    assert choice.kind == "mtp"
    assert "no measured drafter choice" in choice.reason


def test_loader_config_renames_the_sub_configs_the_vision_tower_checks():
    """Pilot on the real checkpoint: mlx-vlm's vision tower refused 'qwen4_moe_vision' (it knows qwen4_exp_vision)."""
    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

    cfg = {
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text", "a": 1},
        "vision_config": {"model_type": "qwen4_moe_vision"},
        "audio_config": {"model_type": "x"},
    }
    out = Qwen4Hooks().loader_config(cfg)
    assert out["model_type"] == "qwen4_exp"
    assert out["text_config"] == {"model_type": "qwen4_exp_text", "a": 1}
    assert out["vision_config"]["model_type"] == "qwen4_exp_vision"
    assert out["audio_config"] == cfg["audio_config"]
    assert cfg["vision_config"]["model_type"] == "qwen4_moe_vision"
    preview = {
        "model_type": "qwen4_exp",
        "vision_config": {"model_type": "qwen4_exp_vision"},
    }
    assert Qwen4Hooks().loader_config(preview) is preview


def test_tiny_profile_shrinks_the_official_config():
    import json
    from pathlib import Path

    from yunshu_verify import tinyckpt

    real = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "qwen4_moe_config.json").read_text()
    )
    tiny = tinyckpt.tiny_config(real, tinyckpt.PROFILES["qwen4_moe"])
    text = tiny["text_config"]
    assert tiny["model_type"] == "qwen4_moe" and text["model_type"] == "qwen4_moe_text"
    assert text["num_hidden_layers"] == 8 and len(text["layer_types"]) == 8
    assert (
        text["num_experts"] == 32
        and text["num_attention_heads"] == 16
        and text["hc_lowrank"] == 256
    )
    assert text["ple_layer_ids"] == [2]
    assert tiny["vision_config"]["depth"] == 2
