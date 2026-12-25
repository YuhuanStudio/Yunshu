"""The pure part of the tiny-checkpoint generator: header comparison against the real layout and the shrunken config (no MLX)."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import tinyckpt as t  # noqa: E402


def write_header(path: Path, tensors: dict) -> None:
    h = {
        k: {"dtype": dt, "shape": sh, "data_offsets": [0, 0]}
        for k, (dt, sh) in tensors.items()
    }
    raw = json.dumps(h).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


REAL = {
    "language_model.model.layers.0.linear_attn.in_proj_qkv.weight": (
        "U32",
        [10240, 640],
    ),
    "language_model.model.layers.0.linear_attn.in_proj_qkv.scales": (
        "BF16",
        [10240, 40],
    ),
    "language_model.model.layers.5.linear_attn.in_proj_qkv.weight": (
        "U32",
        [10240, 640],
    ),
    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": (
        "U32",
        [2500012, 20],
    ),
    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.97.weight": (
        "U32",
        [2500012, 20],
    ),
    "mtp.layers.0.mlp.gate.weight": ("BF16", [512, 2560]),
}


def test_header_roundtrip(tmp_path):
    write_header(tmp_path / "a.safetensors", REAL)
    assert t.read_headers(tmp_path) == {k: (dt, sh) for k, (dt, sh) in REAL.items()}


def test_dropped_layers_and_extra_shards_fold_away():
    tiny = {
        "language_model.model.layers.0.linear_attn.in_proj_qkv.weight": (
            "U32",
            [1024, 32],
        ),
        "language_model.model.layers.0.linear_attn.in_proj_qkv.scales": (
            "BF16",
            [1024, 4],
        ),
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": (
            "U32",
            [500, 20],
        ),
        "mtp.layers.0.mlp.gate.weight": ("BF16", [32, 256]),
    }
    assert t.check_against_real(tiny, REAL, layers=2) == []


def test_a_missing_key_an_extra_key_and_a_dtype_change_are_reported():
    tiny = {
        "language_model.model.layers.0.linear_attn.in_proj_qkv.weight": (
            "BF16",
            [1024, 32],
        ),
        "language_model.model.layers.0.linear_attn.in_proj_qkv.extra": ("BF16", [4]),
        "mtp.layers.0.mlp.gate.weight": ("BF16", [32, 256]),
    }
    d = " | ".join(t.check_against_real(tiny, REAL, layers=2))
    assert (
        "missing in tiny: language_model.model.layers.0.linear_attn.in_proj_qkv.scales"
        in d
    )
    assert (
        "not in real: language_model.model.layers.0.linear_attn.in_proj_qkv.extra" in d
    )
    assert "'BF16', 2) vs real ('U32', 2)" in d or "tiny ('BF16', 2)" in d


def test_the_mtp_head_is_never_dropped_by_depth():
    assert (
        t.normalize_key("mtp.layers.0.mlp.gate.weight", 1)
        == "mtp.layers.0.mlp.gate.weight"
    )
    assert t.normalize_key("language_model.model.layers.7.mlp.gate.weight", 4) is None


def test_tiny_config_keeps_real_fields_and_the_first_layer_types_and_only_existing_quant_overrides():
    real = {
        "text_config": {
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ]
            * 12,
            "ple_layer_ids": [2, 40],
            "head_dim": 256,
        },
        "quantization": {
            "group_size": 64,
            "bits": 2,
            "language_model.model.layers.0.x": {"bits": 8, "group_size": 64},
            "language_model.model.layers.9.x": {"bits": 8, "group_size": 64},
            "mtp.layers.0.y": {"bits": 8, "group_size": 64},
        },
    }
    prof = {"text": {"hidden_size": 256, "num_hidden_layers": 4}}
    c = t.tiny_config(real, prof)
    tc = c["text_config"]
    assert (
        tc["hidden_size"] == 256
        and tc["num_hidden_layers"] == 4
        and tc["head_dim"] == 256
    )
    assert tc["layer_types"] == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    assert tc["ple_layer_ids"] == [2]
    assert set(c["quantization"]) == {
        "group_size",
        "bits",
        "language_model.model.layers.0.x",
        "mtp.layers.0.y",
    }
    assert c["quantization"] == c["quantization_config"]
    assert real["text_config"]["hidden_size"] == 2560, "the real config is not mutated"


def test_alias_resolution_and_unknown_arch(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "TINY_ROOT", tmp_path)
    try:
        t.resolve("tiny://flashnext")
    except FileNotFoundError as exc:
        assert "tinyckpt build flashnext" in str(exc)
    (tmp_path / "flashnext").mkdir()
    (tmp_path / "flashnext" / "config.json").write_text("{}")
    assert t.resolve("tiny://flashnext") == tmp_path / "flashnext"
    assert "flashnext" in t.arch_names()


# -- the cost tiers ----------------------------------------------------------------------------------------------------------
def test_a_tiny_model_runs_cost_0_and_1_cells_only_and_the_rest_are_not_applicable():
    from yunshu_verify import runner
    from yunshu_verify.spec import Cell

    def cell(i, cost, target=("server",)):
        return Cell(
            id=i, covers=("x",), level="L1", kind="http_case", target=target, cost=cost
        )

    plan = runner.select(
        [cell("t1", 1), cell("t2", 2), cell("t0", 0, ("inproc",))],
        target="server",
        traits=frozenset({"tiny", "chat"}),
    )
    assert [c.id for c in plan.run] == ["t1"]
    assert [(c.id, why.split(" ")[0]) for c, why in plan.na] == [("t2", "tier:t2")]
    real = runner.select(
        [cell("t1", 1), cell("t2", 2)], target="server", traits=frozenset({"chat"})
    )
    assert [c.id for c in real.run] == ["t1", "t2"]


def test_cost_defaults_and_validation():
    import pytest

    from yunshu_verify.spec import parse_cell

    base = {"covers": ["x"], "level": "L1", "kind": "http_case"}
    assert parse_cell("a", {**base, "target": ["inproc"]}, "f").cost == 0
    assert parse_cell("b", {**base, "target": ["server"], "est_s": 5}, "f").cost == 2
    assert (
        parse_cell("c", {**base, "target": ["server"], "est_s": 5, "cost": 1}, "f").cost
        == 1
    )
    with pytest.raises(ValueError, match="cost"):
        parse_cell("d", {**base, "target": ["server"], "est_s": 5, "cost": 3}, "f")
    with pytest.raises(ValueError, match="cost"):
        parse_cell("e", {**base, "target": ["server"], "est_s": 5, "cost": 0}, "f")


def test_every_cell_a_tiny_row_could_run_is_declared_and_cheap():
    from yunshu_verify import coverage as cov

    cells = cov.load_specs()
    t1 = [c for c in cells if c.cost == 1]
    assert t1, "at least one T1 cell exists"
    assert all("server" in c.target and c.est_s <= 300 for c in t1), (
        "a T1 cell is a served check that fits a tiny model's budget"
    )


def test_tiny_alias_names_the_catalog_row():
    from yunshu_verify import session

    assert session.catalog_entry("tiny://flashnext")["id"] == "tiny-flashnext"
    assert "tiny" in session.catalog_entry("tiny-flashnext")["traits"]


def test_facts_vars_make_a_long_prompt_without_a_literal():
    from yunshu_verify.executors import restart_case as rc

    assert (
        rc.facts_text(5, 2)
        == "Fact 5: the archive shelf 5 holds ledger volume 38. Fact 6: the archive shelf 6 holds ledger volume 45."
    )


def test_architecture_builders_are_discovered_from_the_tinyarch_package():
    names = t.arch_names()
    assert "flashnext" in names
    for arch, mod in t.discovered().items():
        assert arch == mod.ARCH and "source" in mod.PROFILE and callable(mod.build)


def test_every_profile_names_its_drafter_and_mtp_prefix():
    for arch, prof in t.PROFILES.items():
        if prof.get("drafter"):
            assert prof["drafter"] in ("qwen4", "qwen3_5"), arch
            assert prof["mtp_prefix"].endswith("mtp."), arch
        assert prof["text"]["num_hidden_layers"] >= (3 if arch == "lfm2_vl" else 4), (
            arch
        )
        # Clef, D1 and SmolVLM are not Qwen4: their tinies are kept shallow (no norm detector to satisfy)
        if prof.get("builder", "vlm") == "vlm" and arch not in (
            "clef",
            "lfm2_vl",
            "idefics3",
        ):
            assert prof["text"]["num_hidden_layers"] >= 8, (
                arch
            )  # the Qwen4 norm detector and two full-attention layers need depth
        assert Path(prof["source"]).is_absolute(), arch


def test_qwen35_tiny_config_keeps_two_full_attention_layers_and_the_mtp_quantization():
    layer_types = ["linear_attention"] * 3 + ["full_attention"]
    real = {
        "text_config": {
            "num_hidden_layers": 64,
            "layer_types": layer_types * 16,
            "hidden_size": 5120,
        },
        "vision_config": {"depth": 27},
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "language_model.model.layers.3.mlp.gate_proj": {
                "bits": 8,
                "group_size": 64,
            },
            "language_model.model.layers.40.mlp.gate_proj": {
                "bits": 8,
                "group_size": 64,
            },
            "language_model.mtp.layers.0.mlp.gate_proj": {"bits": 6, "group_size": 64},
        },
    }
    cfg = t.tiny_config(real, t.PROFILES["qwen35"])
    tc = cfg["text_config"]
    assert tc["num_hidden_layers"] == 8 and tc["hidden_size"] == 5120
    assert (
        tc["layer_types"].count("full_attention") == 2 and len(tc["layer_types"]) == 8
    )
    assert cfg["vision_config"]["depth"] == 2
    q = cfg["quantization"]
    assert (
        "language_model.model.layers.3.mlp.gate_proj" in q
        and "language_model.model.layers.40.mlp.gate_proj" not in q
    )
    assert "language_model.mtp.layers.0.mlp.gate_proj" in q
    assert (
        real["text_config"]["num_hidden_layers"] == 64
    )  # the real config is not mutated


def test_flat_text_config_per_layer_lists_and_index_lists_shrink_with_the_depth():
    real = {
        "hidden_size": 4096,
        "num_hidden_layers": 43,
        "compress_ratios": list(range(44)),
        "linear_attn_config": {
            "kda_layers": [0, 1, 2, 4, 40],
            "full_attn_layers": [3, 7, 43],
        },
        "audio_config": {"num_hidden_layers": 12},
        "quantization_config": {
            "group_size": 64,
            "bits": 2,
            "model.layers.1.ffn.w": {"bits": 8, "group_size": 32},
            "model.layers.30.ffn.w": {"bits": 8},
        },
    }
    prof = {
        "text": {"num_hidden_layers": 8},
        "layer_lists": ["compress_ratios"],
        "index_lists": [
            "linear_attn_config.kda_layers",
            "linear_attn_config.full_attn_layers",
        ],
        "audio": {"num_hidden_layers": 2},
    }
    c = t.tiny_config(real, prof)
    assert c["num_hidden_layers"] == 8 and c["compress_ratios"] == list(range(8))
    assert c["linear_attn_config"] == {
        "kda_layers": [0, 1, 2, 4],
        "full_attn_layers": [3, 7],
    }
    assert c["audio_config"]["num_hidden_layers"] == 2
    assert set(c["quantization"]) == {
        "group_size",
        "bits",
        "model.layers.1.ffn.w",
    }  # a flat file's table is read from quantization_config
    assert real["linear_attn_config"]["kda_layers"] == [0, 1, 2, 4, 40]


def test_ignored_real_prefixes_are_not_reported_missing():
    real = {"mtp.0.block.x": ("BF16", [4]), "model.norm.weight": ("BF16", [8])}
    tiny = {"model.norm.weight": ("BF16", [8])}
    assert t.check_against_real(tiny, real, layers=2) == [
        "missing in tiny: mtp.0.block.x"
    ]
    assert t.check_against_real(tiny, real, layers=2, ignore=("mtp.",)) == []


def test_every_profile_builder_kind_exists():
    assert {p.get("builder", "vlm") for p in t.PROFILES.values()} <= {
        "vlm",
        "text",
        "header",
    }


def test_vision_blocks_of_a_vision_model_prefix_fold_with_the_depth():
    assert (
        t.normalize_key("vision_model.blocks.5.attn.proj.weight", 8, blocks=2) is None
    )
    assert (
        t.normalize_key("vision_model.blocks.1.attn.proj.weight", 8, blocks=2)
        == "vision_model.blocks.1.attn.proj.weight"
    )


def test_adapter_tensor_shapes_follow_mlx_lm_orientation():
    assert t.adapter_keys("model.layers.0.self_attn.q_proj", 4, (2048, 1024)) == {
        "model.layers.0.self_attn.q_proj.lora_a": (1024, 4),
        "model.layers.0.self_attn.q_proj.lora_b": (4, 2048),
    }


def test_the_generic_profile_ships_an_adapter_the_engine_can_discover():
    a = t.PROFILES["generic"]["adapter"]
    assert (
        a["name"]
        and a["rank"] > 0
        and all(x.startswith("self_attn.") for x in a["targets"])
    )


def test_tiny_shape_shrinks_only_the_expert_axis_of_expert_tensors():
    assert t.tiny_shape(
        "model.layers.3.mlp.switch_mlp.gate_proj.weight", [288, 2048, 256], 288, 16
    ) == [16, 2048, 256]
    assert t.tiny_shape("model.layers.3.mlp.gate.weight", [288, 4096], 288, 16) == [
        16,
        4096,
    ]
    assert t.tiny_shape(
        "model.layers.3.mlp.down_proj.weight", [4096, 288], 288, 16
    ) == [4096, 288]
    assert t.tiny_shape(
        "model.layers.3.mlp.switch_mlp.gate_proj.weight", [288, 2048, 256], 288, 288
    ) == [288, 2048, 256]


def test_tiny_shape_shrinks_only_the_expert_axis():
    from yunshu_verify.tinyckpt import tiny_shape

    # a packed width equal to the real expert count (256) must keep its size (dsv4 2-bit experts: (E, 2048, 256))
    assert tiny_shape(
        "model.layers.0.ffn.switch_mlp.gate_proj.weight", [256, 2048, 256], 256, 16
    ) == [16, 2048, 256]
    assert tiny_shape("model.layers.0.ffn.gate.weight", [256, 4096], 256, 16) == [
        16,
        4096,
    ]


def test_flashnext_idx8_profile_changes_only_the_indexer_head_count():
    real = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": 40,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"] * 37,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
        },
    }
    base = t.tiny_config(real, t.PROFILES["flashnext"])["text_config"]
    idx8 = t.tiny_config(real, t.PROFILES["flashnext_idx8"])["text_config"]
    assert (base["indexer_n_heads"], idx8["indexer_n_heads"]) == (4, 8)
    for key in (
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "num_attention_heads",
    ):
        assert base[key] == idx8[key] if key in base else key not in idx8
    assert (
        idx8["num_hidden_layers"] == 8
        and idx8["layer_types"] == real["text_config"]["layer_types"][:8]
    )
    assert "indexer_n_heads" not in t.PROFILES["flashnext"]["text"]


def test_flashnext_nople_profile_drops_every_ple_layer():
    from yunshu_verify import tinyckpt

    real = {
        "model_type": "qwen4_exp",
        "text_config": {
            "num_hidden_layers": 48,
            "layer_types": ["linear_attention"] * 48,
            "ple_layer_ids": [2, 5, 9],
        },
    }
    prof = tinyckpt.PROFILES["flashnext_nople"]
    assert "flashnext_nople" in tinyckpt.arch_names()
    assert tinyckpt.tiny_config(real, prof)["text_config"]["ple_layer_ids"] == []
    assert tinyckpt.tiny_config(real, tinyckpt.PROFILES["flashnext"])["text_config"][
        "ple_layer_ids"
    ] == [2, 5]


def test_a_star_ignore_entry_is_a_substring_and_the_nople_profile_uses_it():
    from yunshu_verify import tinyckpt

    real = {
        "language_model.model.layers.1.ple.value_proj.weight": ("U32", [4, 4]),
        "language_model.model.layers.0.mlp.gate.weight": ("BF16", [4, 4]),
    }
    tiny = {"language_model.model.layers.0.mlp.gate.weight": ("BF16", [4, 4])}
    assert tinyckpt.check_against_real(tiny, real, 8) != []
    assert tinyckpt.check_against_real(tiny, real, 8, ignore=("*.ple.",)) == []
    assert tinyckpt.PROFILES["flashnext_nople"]["ignore"] == ("*.ple.",)


def test_glm5_mtp_profile_keeps_the_checkpoints_own_head_and_glm5_still_leaves_it_out():
    """The generic layer drafts from ``language_model.mtp.0.*`` (round_driver/mtp_head.py); the GLM-5.3 T1 checkpoint that carries
    it is its own profile, the older one (other lines' cells) keeps ignoring the head."""
    prof, plain = t.PROFILES["glm5_mtp"], t.PROFILES["glm5"]
    assert "glm5_mtp" in t.arch_names()
    assert "ignore" not in prof and plain["ignore"] == ("language_model.mtp.",)
    assert prof["builder"] == "header" and prof["source"] == plain["source"]
    assert prof["text"] == plain["text"]
    real = {
        "language_model.model.layers.0.mlp.gate_proj.weight": ("U32", [8, 8]),
        "language_model.mtp.0.eh_proj.weight": ("BF16", [8, 16]),
        "language_model.mtp.0.block.self_attn.q_a_proj.weight": ("U32", [8, 8]),
    }
    layers = prof["text"]["num_hidden_layers"]
    assert t.check_against_real(real, real, layers, ignore=prof.get("ignore", ())) == []
    headless = {k: v for k, v in real.items() if ".mtp." not in k}
    assert (
        len(t.check_against_real(headless, real, layers, ignore=prof.get("ignore", ())))
        == 2
    )
    assert t.check_against_real(headless, real, layers, ignore=plain["ignore"]) == []
