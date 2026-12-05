"""Damaged engines for the reference cell, and the float32 copy a half-precision checkpoint is compared in.

``fp32_copy(dir)``: a copy of a bf16 / fp16 checkpoint directory with every floating tensor cast to float32 and the config's dtype set to float32, so the
reference cell can run BOTH stock mlx-vlm and the engine in float32 with the tight float32 tolerance (a half-precision rounding step is ~0.06 on a -9.5
log-probability and would hide the mutants). None for a quantized checkpoint (packed integer weights cannot be cast): that family keeps the half-precision tolerance.

``run(model_dir, damage)``: serve ``model_dir`` through the real gateway, apply ``damage(layers, nn, mx)`` to the ENGINE's language model after load, run the cell.

``python -m tests.support.zeroadapt_mutants --dir DIR``: the proof on an existing checkpoint: clean engine passes, every mutant fails (all in float32).
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

BIG = 50_000_000  # elements


def fp32_copy(model_dir: Path) -> Path | None:
    import mlx.core as mx

    src = Path(model_dir)
    files = sorted(src.glob("*.safetensors"))
    if not files:
        return None
    out = Path(tempfile.mkdtemp(prefix="zeroadapt-fp32-")) / src.name
    out.mkdir(parents=True)
    for f in src.iterdir():
        if f.suffix != ".safetensors" and f.is_file():
            shutil.copy2(f, out / f.name)
    for f in files:
        weights = mx.load(str(f))
        if any(
            not mx.issubdtype(w.dtype, mx.floating)
            for w in weights.values()
            if w.ndim >= 2
        ):
            shutil.rmtree(out.parent, ignore_errors=True)
            return None  # packed integer weights: quantized
        # a huge table (the per-layer embeddings of a Gemma-4 tiny are 4 GB) keeps its dtype: both sides read the same rounded values, so it adds no noise
        mx.save_safetensors(
            str(out / f.name),
            {
                k: (
                    w.astype(mx.float32)
                    if mx.issubdtype(w.dtype, mx.floating) and w.size <= BIG
                    else w
                )
                for k, w in weights.items()
            },
            metadata={"format": "mlx"},
        )
    cfg = json.loads((out / "config.json").read_text())
    for holder in (
        cfg,
        cfg.get("text_config") or {},
        cfg.get("vision_config") or {},
        cfg.get("audio_config") or {},
    ):
        for key in ("torch_dtype", "dtype"):
            if key in holder:
                holder[key] = "float32"
    cfg["torch_dtype"] = "float32"
    (out / "config.json").write_text(json.dumps(cfg))
    return out


def _body(engine):
    body = (
        engine._model.language_model
        if hasattr(engine._model, "language_model")
        else engine._model
    )
    # adapter -> Model -> the decoder stack that owns layers and the final norm
    while not hasattr(body, "norm") and hasattr(body, "model"):
        body = body.model
    return body


def _scaled(nn, inner, factor):
    class Scaled(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner

        def __call__(self, x):
            return self.inner(x) * factor

    return Scaled()


def damage_scale(layers, nn, mx, body=None):
    """The final hidden state 1% too large: 1% on the logits. (A scale on one layer's MLP or o_proj is invisible to a model with post-norms such as Gemma:
    its post-norm re-normalizes the output.)"""
    body.norm = _scaled(nn, body.norm, 1.01)


def damage_rope(layers, nn, mx, body=None):
    """A wrong rope base (x64) in every attention layer that has a plain rope."""
    for layer in layers:
        att = layer.self_attn
        rope = getattr(att, "rope", None)
        if rope is not None and hasattr(rope, "base"):
            att.rope = nn.RoPE(
                rope.dims, traditional=rope.traditional, base=rope.base * 64.0
            )


def damage_norm(layers, nn, mx, body=None):
    """A dropped norm: the first layer's post-attention norm replaced by the identity (an input norm is invisible to a model whose attention
    normalizes q, k and v after the projections)."""
    layers[0].post_attention_layernorm = nn.Identity()


DAMAGES = {
    "scale-1pct": damage_scale,
    "rope-base": damage_rope,
    "dropped-norm": damage_norm,
}


def run(model_dir: Path, damage=None):
    import mlx.core as mx
    import mlx.nn as nn

    from tests.support import zeroadapt_reference as ref
    from tests.support.cpu_serve import serve

    # memory admission off: a float32 copy of a tiny with big tables, on a Mac other jobs share, would otherwise be refused as too long for free memory
    with serve(model_dir, YUNSHU_MEMORY_ADMISSION=0) as (client, engine):
        if damage is not None:
            damage(_body(engine).layers, nn, mx, body=_body(engine))
        return ref.reference_cell(client, model_dir, ref.prompts_text(), engine=engine)


def main() -> int:
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    src = Path(sys.argv[sys.argv.index("--dir") + 1])
    copy = fp32_copy(src)
    if copy is None:
        print("quantized or empty checkpoint: no float32 copy")
        return 2
    bad = 0
    status, why = run(copy)
    print(f"clean engine (float32): {status} {why}")
    bad += status != "pass"
    for name, damage in DAMAGES.items():
        status, why = run(copy, damage)
        print(f"mutant {name}: {status} {why[:160]}")
        bad += status != "fail"
    print("PROOF OK" if not bad else f"PROOF FAILED ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
