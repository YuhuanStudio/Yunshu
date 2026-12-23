"""The Thinker's audio tower, stage by stage, against Fish's own torch encoder in float32 (gpuq).

For every stage (convolutions, each of the 32 layers, final norm, projector) the relative error of ours, and, to
locate a difference inside an attention layer, two variants of ours: the rotary table taken from the reference, and
attention written out instead of ``mx.fast``. Prints the first stage above the tolerance; exits 1 if the output is.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def first_jump(errors: list[tuple[str, float]], tolerance: float) -> str:
    """The first stage whose error is above ``tolerance``, or ""."""
    return next((name for name, e in errors if e > tolerance), "")


def reference(args, mel: np.ndarray) -> tuple[dict, np.ndarray]:
    """``(stage -> output, rotary table)`` of Fish's encoder on CPU in float32."""
    spec = importlib.util.spec_from_file_location(
        "check_fish_thinker_parity",
        Path(__file__).with_name("check_fish_thinker_parity.py"),
    )
    parity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parity)
    import torch

    model = parity.fish_encoder(args)
    taps: dict = {}
    stages = [
        model.conv2d1,
        model.conv2d2,
        model.conv2d3,
        model.conv_out,
        *model.layers,
    ]
    stages += [model.ln_post, model.proj2]
    for name, module in zip(stage_names(), stages, strict=True):
        module.register_forward_hook(
            lambda _m, _i, out, name=name: taps.__setitem__(name, out.numpy().copy())
        )
    with torch.no_grad():
        model(torch.from_numpy(mel), torch.tensor([mel.shape[1]]))
    return taps, model.freqs_cis.float().numpy()


def stage_names() -> list[str]:
    return [
        "conv1",
        "conv2",
        "conv3",
        "conv_out",
        *[f"layer{i}" for i in range(32)],
        "ln_post",
        "proj2",
    ]


def ours(mx, nn, encoder, mel, table=None, written_out=False) -> dict:
    """``AudioEncoder.__call__`` in float32, stage by stage; optionally with the reference's rotary ``table``
    and/or attention written out."""
    taps = {}
    blocks = mel.shape[1] // 100
    x = mel.astype(mx.float32).reshape(128, blocks, 100).transpose(1, 0, 2)[..., None]
    for name in ("conv1", "conv2", "conv3"):
        taps[name] = getattr(encoder, "conv2d" + name[-1])(x)
        x = nn.gelu(taps[name])  # the reference's hook sits before the activation too
    x = encoder.conv_out(x.transpose(0, 2, 3, 1).reshape(1, blocks * 13, -1))
    taps["conv_out"] = x
    for i, layer in enumerate(encoder.layers):
        if table is None and not written_out:
            x = layer(x)
        else:
            h = layer.self_attn_layer_norm(x)
            x = x + attention(mx, layer.self_attn, h, table, written_out)
            x = x + layer.fc2(nn.gelu(layer.fc1(layer.final_layer_norm(x))))
        taps[f"layer{i}"] = x
        mx.eval(x)
    taps["ln_post"] = encoder.ln_post(x)
    taps["proj2"] = encoder.proj2(nn.gelu(encoder.proj1(taps["ln_post"])))
    return taps


def attention(mx, module, x, table, written_out):
    length, heads, dim = x.shape[1], module.heads, module.head_dim

    def project(layer):
        return layer(x).reshape(1, length, heads, dim).transpose(0, 2, 1, 3)

    q, k, v = project(module.q_proj), project(module.k_proj), project(module.v_proj)
    if table is None:
        positions = mx.arange(length, dtype=mx.float32)
        freq = 1.0 / (10000.0 ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
        angles = positions[:, None] * freq[None, :]
        cos = mx.cos(angles).astype(mx.bfloat16).astype(mx.float32)
        sin = mx.sin(angles).astype(mx.bfloat16).astype(mx.float32)
    else:
        cos, sin = mx.array(table[:length, :, 0]), mx.array(table[:length, :, 1])

    def rotate(t):
        pairs = t.reshape(1, heads, length, -1, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        c, s = cos[None, None], sin[None, None]
        return mx.stack((a * c - b * s, a * s + b * c), axis=-1).reshape(t.shape)

    q, k = rotate(q), rotate(k)
    idx = mx.arange(length)
    allowed = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= idx[:, None] - 255)
    mask = mx.where(allowed, 0.0, -float("inf"))
    if written_out:
        scores = (q @ k.transpose(0, 1, 3, 2)) * dim**-0.5 + mask
        y = mx.softmax(scores, axis=-1, precise=True) @ v
    else:
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim**-0.5, mask=mask)
    return module.out_proj(y.transpose(0, 2, 1, 3).reshape(1, length, -1))


def relative(mx, got, want: np.ndarray, frames: int) -> float:
    a = np.array(got.astype(mx.float32))
    if want.ndim == 4:  # torch NCHW against our NHWC
        a = a.transpose(0, 3, 1, 2)
    else:
        a = a.reshape(-1, a.shape[-1])[
            :frames
        ]  # ours keeps the tail block's padded slots
        want = want.reshape(-1, want.shape[-1])[:frames]
    return float(np.linalg.norm(a - want) / np.linalg.norm(want))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("--atd-code", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.002)
    parser.add_argument(
        "--both",
        action="store_true",
        help="run with MLX_ENABLE_TF32=0 (judged) and then with MLX's default (stated only)",
    )
    args = parser.parse_args()
    if args.both:
        command = [
            sys.executable,
            __file__,
            *[a for a in sys.argv[1:] if a != "--both"],
        ]
        codes = {}
        for tf32 in ("0", "1"):
            print(f"MLX_ENABLE_TF32={tf32}", flush=True)
            env = {**os.environ, "MLX_ENABLE_TF32": tf32}
            codes[tf32] = subprocess.run(command, env=env).returncode
        raise SystemExit(codes["0"])
    sys.path.insert(0, str(REPO / "python"))

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.utils import load_audio

    from yunshu_engine.arch.fish_omni.audio_layout import frame_token_count
    from yunshu_engine.arch.fish_omni.processor import clip_features
    from yunshu_engine.turn_detect.audio_encoder import AudioEncoder

    pcm = np.asarray(load_audio(str(args.wav), sr=16000), dtype=np.float32)
    features, mask = clip_features([pcm])
    frames = int(mask.sum())
    mel = features[0, :, :frames]
    want, table = reference(args, mel)
    tokens = frame_token_count(frames)

    encoder = AudioEncoder(output_dim=2048)
    weights = {}
    for shard in sorted(args.converted.glob("*.safetensors")):
        for key, value in mx.load(str(shard)).items():
            if key.startswith("audio_encoder."):
                weights[key.removeprefix("audio_encoder.")] = value
    encoder.load_weights(list(weights.items()), strict=True)
    padded = mx.array(np.pad(mel, ((0, 0), (0, -frames % 100))))
    runs = {
        "ours": ours(mx, nn, encoder, padded),
        "reference table": ours(mx, nn, encoder, padded, table=table),
        "written out": ours(mx, nn, encoder, padded, table=table, written_out=True),
    }
    errors = {name: [] for name in runs}
    for stage in stage_names():
        row = {}
        for name, taps in runs.items():
            got = taps[stage]
            if stage.startswith("conv") and stage != "conv_out":
                ref = want[stage]
                row[name] = relative(mx, got[: ref.shape[0]], ref, tokens)
            else:
                row[name] = relative(mx, got, want[stage], tokens)
            errors[name].append((stage, row[name]))
        print(stage, "  ".join(f"{n} {e:.2e}" for n, e in row.items()), flush=True)
    for name, list_ in errors.items():
        print(
            f"{name}: first stage above {args.tolerance}: {first_jump(list_, args.tolerance)!r}"
        )
    error = relative(mx, runs["ours"]["proj2"], want["proj2"], tokens)
    print(f"output: relative error {error:.2e}", flush=True)
    if error > args.tolerance:
        raise SystemExit("the tower's output differs from the reference")
    print(json.dumps({"tokens": tokens, "frames": frames}))


if __name__ == "__main__":
    main()
