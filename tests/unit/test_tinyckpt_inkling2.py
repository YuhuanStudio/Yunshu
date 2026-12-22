"""The Inkling-2 tiny builder (T1): which real tensors it keeps, the shapes it cuts, and a build from a miniature real-layout source."""

import json
import struct

import numpy as np

from yunshu_verify.tinyarch import inkling2 as arch
from yunshu_verify.tinyckpt import read_headers


def test_keep_takes_the_first_layers_their_queries_and_the_first_vision_layers():
    assert arch.keep("model.llm.layers.11.mlp.gate.weight")
    assert not arch.keep("model.llm.layers.12.mlp.gate.weight")
    assert arch.keep("model.llm.attn_res.attn_queries.10")
    assert not arch.keep(
        "model.llm.attn_res.attn_queries.11"
    )  # one per layer from the second
    assert arch.keep("model.llm.attn_res.mlp_queries.11")
    assert not arch.keep("model.llm.attn_res.mlp_queries.12")
    assert arch.keep("model.visual.backbone.layers.1.ln_1.weight")
    assert not arch.keep("model.visual.backbone.layers.2.ln_1.weight")
    assert arch.keep("model.llm.unembed.weight")
    assert not arch.keep("layers.0.dflare_norm.weight")  # the MTP file's own names


def test_shapes_cut_the_expert_axis_the_cross_pass_queries_and_the_window_table():
    assert arch.tiny_shape(
        "model.llm.layers.3.mlp.experts.w13_weight", [128, 2304, 1152], 128
    ) == [16, 2304, 1152]
    assert arch.tiny_shape(
        "model.llm.layers.3.mlp.experts.w13_weight_amax", [128], 128
    ) == [16]
    assert arch.tiny_shape(
        "model.llm.layers.3.mlp.experts.w13_weight_outer_scale_denominator", [1], 128
    ) == [1]
    assert arch.tiny_shape("model.llm.layers.3.mlp.gate.weight", [128, 2304], 128) == [
        16,
        2304,
    ]
    assert arch.tiny_shape(
        "model.llm.middle_cycle_cross_pass_queries", [24, 2304], 128
    ) == [12, 2304]
    # a windowed layer's relative-logit table is as wide as its window, a global layer's keeps the real extent
    assert arch.tiny_shape(
        "model.llm.layers.3.attn.rel_logits_proj.proj", [16, 1024], 128
    ) == [16, arch.Tiny.window]
    assert arch.tiny_shape(
        "model.llm.layers.5.attn.rel_logits_proj.proj", [16, 1024], 128
    ) == [16, 1024]


def _write_source(root):
    """A miniature source in the real layout: two kept layers' worth of the tensors the builder cuts, one dropped layer, one MTP-less file."""
    rng = np.random.default_rng(0)
    tensors = {
        "model.llm.layers.0.mlp.experts.w13_weight": (
            "U8",
            [128, 4, 3],
            rng.integers(0, 255, 128 * 12, dtype=np.uint8).tobytes(),
        ),
        "model.llm.layers.0.mlp.experts.w13_weight_amax": (
            "F32",
            [128],
            np.arange(128, dtype=np.float32).tobytes(),
        ),
        "model.llm.layers.0.mlp.gate.weight": (
            "BF16",
            [128, 2],
            rng.integers(0, 255, 128 * 4, dtype=np.uint8).tobytes(),
        ),
        "model.llm.layers.0.attn.rel_logits_proj.proj": (
            "BF16",
            [2, 128],
            np.arange(512, dtype=np.uint16).astype(np.uint8).tobytes(),
        ),
        "model.llm.layers.20.mlp.gate.weight": ("BF16", [128, 2], bytes(128 * 4)),
        "model.llm.embed.weight": ("BF16", [3, 2], bytes(12)),
    }
    header, offset, body = {"__metadata__": {"format": "pt"}}, 0, b""
    for key, (dtype, shape, data) in tensors.items():
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        body += data
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + body)
    cfg = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "mtp_config": {"block_size": 8},
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "num_hidden_layers": 24,
            "n_routed_experts": 128,
            "sliding_window_size": 1024,
            "local_layer_ids": [0, 1, 6, 20],
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": False,
            },
        },
        "vision_config": {"num_hidden_layers": 23},
    }
    (root / "config.json").write_text(json.dumps(cfg))
    sidecar = {
        "mtp": {"parameter_groups": []},
        "quant_method": "inkling2",
        "model": {
            "parameter_groups": [
                {
                    "weight_transform": "nvfp4_nearest",
                    "tensors": ["model.llm.layers.0.mlp.experts.w13_weight"],
                },
                {
                    "weight_transform": "mxfp8_nearest",
                    "tensors": ["model.llm.layers.20.mlp.experts.w13_weight"],
                },
            ]
        },
    }
    (root / "hf_quant_config.json").write_text(json.dumps(sidecar))
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
    ):
        (root / name).write_text("{}")


def test_build_cuts_a_real_layout_source_and_keeps_the_loader_inputs(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _write_source(src)
    report = arch.build({**arch.PROFILE, "source": str(src)}, out)
    assert report["diffs"] == []
    header = read_headers(out)
    assert header["model.llm.layers.0.mlp.experts.w13_weight"] == ("U8", [16, 4, 3])
    assert header["model.llm.layers.0.mlp.gate.weight"] == ("BF16", [16, 2])
    assert header["model.llm.layers.0.attn.rel_logits_proj.proj"] == (
        "BF16",
        [2, arch.Tiny.window],
    )
    assert "model.llm.layers.20.mlp.gate.weight" not in header
    cfg = json.loads((out / "config.json").read_text())
    text = cfg["text_config"]
    assert (
        text["num_hidden_layers"],
        text["n_routed_experts"],
        text["sliding_window_size"],
    ) == (12, 16, 64)
    assert text["local_layer_ids"] == [0, 1, 6]
    assert text["loop_config"]["core_end"] == 12
    assert "mtp_config" not in cfg and "quantization" not in cfg
    assert cfg["quantization_config"] == {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
    }
    sidecar = json.loads((out / "hf_quant_config.json").read_text())
    assert "mtp" not in sidecar
    assert [g["tensors"] for g in sidecar["model"]["parameter_groups"]] == [
        ["model.llm.layers.0.mlp.experts.w13_weight"]
    ]
    # the first 16 real experts' bytes are the tiny's (values stay in the real range)
    raw = (out / "model.safetensors").read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    info = json.loads(raw[8 : 8 + n])["model.llm.layers.0.mlp.experts.w13_weight_amax"]
    start = 8 + n + info["data_offsets"][0]
    assert np.frombuffer(raw[start : start + 64], dtype=np.float32).tolist() == list(
        range(16)
    )


def test_inkling2_builder_is_discoverable_for_the_existing_checkpoint():
    from yunshu_verify import tinyckpt

    assert tinyckpt.discovered()["inkling2"] is arch
    assert arch.PROFILE["text"]["num_hidden_layers"] == arch.Tiny.layers


def test_deleted_glm_and_deepseek_sources_have_pinned_hub_provenance():
    from yunshu_verify.tinyckpt import PROFILES

    assert (PROFILES["dsv4"]["hf_repo"], PROFILES["dsv4"]["revision"]) == (
        "Jundot/DeepSeek-V4-Flash-0731-oQ2e-mtp",
        "ec46734e00b9248a56f8bf5f7b6dc5b52bb9bcd2",
    )
    for name in ("glm5", "glm5_mtp"):
        assert (PROFILES[name]["hf_repo"], PROFILES[name]["revision"]) == (
            "Jundot/GLM-5.3-Flash-oQ2e-mtp",
            "1ded42263305c0389534aa9a0f8905d373ef1e19",
        )


def test_inkling_fetch_selects_shards_with_retained_tensors(tmp_path, monkeypatch):
    import json

    import huggingface_hub

    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            (tmp_path / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.llm.layers.0.attn.weight": "kept.safetensors",
                            "model.llm.layers.20.attn.weight": "dropped.safetensors",
                            "model.visual.backbone.layers.0.weight": "vision.safetensors",
                        }
                    }
                )
            )

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    arch.fetch_source(arch.PROFILE, tmp_path)
    assert calls[1]["allow_patterns"] == ["kept.safetensors", "vision.safetensors"]
    assert all(call["token"] is False for call in calls)
    assert all(call["revision"] == arch.PROFILE["revision"] for call in calls)
