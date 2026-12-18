"""Compare a small Fish audio encoder against a PyTorch reference on gpuq."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
import torch.nn.functional as functional

from yunshu_engine.turn_detect.audio_encoder import AudioEncoder


def main():
    torch.manual_seed(9)
    model = AudioEncoder(width=16, heads=2, ffn=24, layers=1, channels=2, output_dim=12)
    rng = np.random.default_rng(9)
    mel = rng.normal(size=(128, 300)).astype(np.float32)
    # Supply identical random tensors, translating PyTorch convolution OIHW to MLX OHWI.
    weights = {}
    from mlx.utils import tree_flatten, tree_unflatten

    flat = tree_flatten(model.parameters())
    for name, value in flat:
        a = rng.normal(0, 0.02, size=value.shape).astype(np.float32)
        if name.endswith("layer_norm.weight") or name == "ln_post.weight":
            a += 1
        weights[name] = a
    model.update(tree_unflatten([(k, mx.array(v)) for k, v in weights.items()]))
    actual = np.array(model(mx.array(mel)))
    for frames in (100, 200):
        prefix = np.array(model(mx.array(mel[:, :frames])))
        prefix_error = np.max(np.abs(prefix - actual[:, : frames // 100 * 13]))
        print(f"{frames}-frame causal prefix max error: {prefix_error:.9g}")
        assert prefix_error < 3e-5
    mlx_x = mx.array(mel).reshape(128, 3, 100).transpose(1, 0, 2)[..., None]
    mlx_conv = []
    for layer in (model.conv2d1, model.conv2d2, model.conv2d3):
        mlx_x = nn.gelu(layer(mlx_x))
        mlx_conv.append(np.array(mlx_x))
    mlx_x = model.conv_out(mlx_x.transpose(0, 2, 3, 1).reshape(1, 39, -1))
    mlx_conv_out = np.array(mlx_x)
    mlx_layer = np.array(model.layers[0](mlx_x))

    def tensor(name):
        return torch.from_numpy(weights[name])

    def linear(x, name):
        return functional.linear(
            x,
            tensor(name + ".weight"),
            tensor(name + ".bias") if name + ".bias" in weights else None,
        )

    def norm(x, name):
        return functional.layer_norm(
            x, (16,), tensor(name + ".weight"), tensor(name + ".bias"), eps=1e-5
        )

    x = torch.from_numpy(mel).reshape(128, 3, 100).permute(1, 0, 2).unsqueeze(1)
    for i, name in enumerate(("conv2d1", "conv2d2", "conv2d3")):
        x = functional.gelu(
            functional.conv2d(
                x,
                tensor(name + ".weight").permute(0, 3, 1, 2),
                tensor(name + ".bias"),
                stride=2,
                padding=1,
            )
        )
        print(
            f"{name} max error: {np.max(np.abs(mlx_conv[i] - x.permute(0, 2, 3, 1).detach().numpy())):.9g}"
        )
    x = linear(x.permute(0, 3, 1, 2).reshape(1, 39, -1), "conv_out")
    print(
        f"conv_out max error: {np.max(np.abs(mlx_conv_out - x.detach().numpy())):.9g}"
    )
    residual = x
    x = norm(x, "layers.0.self_attn_layer_norm")
    q, k, v = [
        linear(x, "layers.0.self_attn." + p + "_proj")
        .reshape(1, 39, 2, 8)
        .transpose(1, 2)
        for p in ("q", "k", "v")
    ]
    angles = (
        torch.arange(39)[:, None] / (10000.0 ** (torch.arange(0, 8, 2) / 8))[None, :]
    )
    cos, sin = angles.cos().bfloat16().float(), angles.sin().bfloat16().float()

    def rotate(x):
        a, b = x.reshape(1, 2, 39, 4, 2).unbind(-1)
        return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).reshape_as(x)

    x = (
        functional.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        .transpose(1, 2)
        .reshape(1, 39, 16)
    )
    x = residual + linear(x, "layers.0.self_attn.out_proj")
    x = x + linear(
        functional.gelu(linear(norm(x, "layers.0.final_layer_norm"), "layers.0.fc1")),
        "layers.0.fc2",
    )
    print(
        f"transformer max error: {np.max(np.abs(mlx_layer - x.detach().numpy())):.9g}"
    )
    x = linear(functional.gelu(linear(norm(x, "ln_post"), "proj1")), "proj2")
    error = np.max(np.abs(actual - x.detach().numpy()))
    print(f"max absolute error: {error:.9g}")
    # Cross-framework float32 projections and normalization accumulate rounding.
    assert error < 3e-5
    print("complete")


if __name__ == "__main__":
    main()
