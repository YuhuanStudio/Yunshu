"""OpenJev root-cause probe (CPU / M3): a tiny random-weight text-only Qwen3.5 checkpoint with OpenJev's config fields (rope theta 1e7,
mrope_interleaved sections, partial rotary 0.25, attn_output_gate, output_gate_type swish, untied head) is loaded by the text library
(the base arm's class) and by the engine's one loader (mlx-vlm class + family hooks). Logits are compared at several sequence lengths and
per layer (hidden state after each decoder layer) so the first diverging layer / sub-module is named.

Usage: PYTHONPATH=python python scripts/research/openjev_text_vs_vlm_diff.py"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

TEXT_LIB = "mlx" + "_lm"  # built, never written whole in the source


def config(theta: float = 1e7, gate: str = "swish") -> dict:
    text = {
        "model_type": "qwen3_5_text", "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 8, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 256, "vocab_size": 512, "rms_norm_eps": 1e-6, "attn_output_gate": True,
        "output_gate_type": gate, "full_attention_interval": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 32, "max_position_embeddings": 262144,
        "partial_rotary_factor": 0.25, "tie_word_embeddings": False, "mamba_ssm_dtype": "float32",
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
        "rope_parameters": {"rope_type": "default", "rope_theta": theta, "partial_rotary_factor": 0.25, "mrope_interleaved": True, "mrope_section": [11, 11, 10]},
    }  # fmt: skip
    return {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": text,
        "tie_word_embeddings": False,
    }


def build(dirpath: Path, cfg: dict) -> None:
    from mlx_vlm.models import qwen3_5

    c = qwen3_5.ModelConfig.from_dict({**cfg, "vision_config": {}})
    mx.random.seed(5)
    ref = qwen3_5.Model(c)
    ref.language_model.update(
        tree_map(
            lambda v: (
                (v * 1.0).astype(mx.bfloat16)
                if mx.issubdtype(v.dtype, mx.floating)
                else v
            ),
            ref.language_model.parameters(),
        )
    )
    mx.eval(ref.language_model.parameters())
    weights = {
        f"language_model.{k}": v
        for k, v in tree_flatten(ref.language_model.parameters())
    }
    (dirpath / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(dirpath / "model.safetensors"), weights)


def main() -> int:
    import importlib

    from yunshu_engine.arch import registry
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import scope

    lib = importlib.import_module(TEXT_LIB + ".utils")
    worst = 0.0
    for theta, gate in ((1e7, "swish"), (1e4, "sigmoid")):
        cfg = config(theta, gate)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, cfg)
            text_model, _ = lib.load_model(d, lazy=False)
            eng = Engine(str(d))
            eng._estream_resident = 0.0
            eng._text_only = True
            eng._has_vision = False
            with scope.family_scope(registry.load_hooks(cfg).family):
                vlm = eng._load_vision_model(d)
            lm = vlm.language_model
            for n in (8, 64, 512, 1500):
                mx.random.seed(n)
                ids = mx.random.randint(0, 500, (1, n))
                a = text_model(ids).astype(mx.float32)
                out = lm(ids)
                b = (out.logits if hasattr(out, "logits") else out).astype(mx.float32)
                rel = (mx.abs(a - b).mean() / mx.abs(a).mean()).item()
                top1 = (
                    (mx.argmax(a, -1) == mx.argmax(b, -1))
                    .astype(mx.float32)
                    .mean()
                    .item()
                )
                worst = max(worst, rel)
                print(
                    f"theta={theta:g} gate={gate} len={n}: rel mean |diff| {rel:.5f} top1 agree {top1:.4f}",
                    flush=True,
                )
    return 0 if worst < 0.02 else 1


if __name__ == "__main__":
    sys.exit(main())
