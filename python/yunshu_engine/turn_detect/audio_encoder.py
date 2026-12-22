# SPDX-License-Identifier: Apache-2.0
# Upstream (derived): fishaudio/realtime1-mini-atd (Apache-2.0) audio_encoder_fish_atd.py @ 3fd38d6f911f669452215168e4f97811acee70f7
# Adapted from Fish Audio Realtime1-Mini-ATD audio_encoder_fish_atd.py.
"""Fish causal audio encoder for complete 100-frame convolution blocks.

The checkpoint re-encodes each window: convolution blocks are independent, while
attention spans all 39 resulting frames and is causal.
"""

import mlx.core as mx
import mlx.nn as nn


class AudioAttention(nn.Module):
    def __init__(self, width: int, heads: int, left: int = 255):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.left = left
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def __call__(self, x):
        length = x.shape[1]

        def project(layer):
            return (
                layer(x)
                .reshape(1, length, self.heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )

        q, k, v = project(self.q_proj), project(self.k_proj), project(self.v_proj)
        # Fish caches the interleaved RoPE cos/sin in bfloat16 before applying it.
        positions = mx.arange(length, dtype=mx.float32)
        freq = 1.0 / (
            10000.0
            ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim)
        )
        angles = positions[:, None] * freq[None, :]
        cos = mx.cos(angles).astype(mx.bfloat16).astype(mx.float32)[None, None, :, :]
        sin = mx.sin(angles).astype(mx.bfloat16).astype(mx.float32)[None, None, :, :]

        def rotate(t):
            dtype = t.dtype
            pairs = t.astype(mx.float32).reshape(1, self.heads, length, -1, 2)
            a, b = pairs[..., 0], pairs[..., 1]
            return (
                mx.stack((a * cos - b * sin, a * sin + b * cos), axis=-1)
                .reshape(t.shape)
                .astype(dtype)
            )

        q, k = rotate(q), rotate(k)
        idx = mx.arange(length)
        allowed = (idx[None, :] <= idx[:, None]) & (
            idx[None, :] >= idx[:, None] - self.left
        )
        mask = mx.where(allowed, 0.0, -float("inf")).astype(q.dtype)
        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=mask
        )
        return self.out_proj(y.transpose(0, 2, 1, 3).reshape(1, length, -1))


class AudioEncoderLayer(nn.Module):
    def __init__(self, width: int, heads: int, ffn: int):
        super().__init__()
        self.self_attn = AudioAttention(width, heads)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ffn)
        self.fc2 = nn.Linear(ffn, width)
        self.final_layer_norm = nn.LayerNorm(width)

    def __call__(self, x):
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


class AudioEncoder(nn.Module):
    # The tower and projector compute in float32 whatever the weights are stored in: in bfloat16 the output is
    # 12 % (Thinker) / 1.6 to 4.7 % (ATD) off Fish's own float32 encoder, the last layers adding most of it.
    # On an M5, MLX runs a float32 matmul in reduced precision (TF32) unless MLX_ENABLE_TF32=0: the Thinker's tower
    # as served is 1.9 % off Fish's float32, and 3e-5 with it off. The server keeps MLX's default (it is one
    # switch for every float32 matmul of every model).
    compute = mx.float32

    def __init__(
        self, width=1280, heads=20, ffn=5120, layers=32, channels=480, output_dim=2560
    ):
        super().__init__()
        self.conv2d1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv_out = nn.Linear(channels * 16, width, bias=False)
        self.layers = [AudioEncoderLayer(width, heads, ffn) for _ in range(layers)]
        self.ln_post = nn.LayerNorm(width)
        self.proj1 = nn.Linear(width, width)
        self.proj2 = nn.Linear(width, output_dim)

    def __call__(self, mel):
        if (
            mel.ndim != 2
            or mel.shape[0] != 128
            or mel.shape[1] == 0
            or (mel.shape[1] > 100 and mel.shape[1] % 100)
        ):
            raise ValueError(
                "expected 128 mel bins and whole 100-frame blocks, or one shorter block"
            )
        # a clip under one block is convolved at its own length, as Fish pads only to the batch's longest block
        width = min(mel.shape[1], 100)
        blocks = mel.shape[1] // width
        # The reference splits the time axis into separate 100-frame CNN blocks.
        x = (
            mel.astype(self.compute)
            .reshape(128, blocks, width)
            .transpose(1, 0, 2)[..., None]
        )
        x = nn.gelu(self.conv2d1(x))
        x = nn.gelu(self.conv2d2(x))
        x = nn.gelu(self.conv2d3(x))
        # Match PyTorch's (batch, time, channel, frequency) flatten order.
        x = x.transpose(0, 2, 3, 1)
        x = x.reshape(1, blocks * x.shape[1], -1)
        x = self.conv_out(x)
        for layer in self.layers:
            x = layer(x)
        out = self.proj2(nn.gelu(self.proj1(self.ln_post(x))))
        # rounded once, to what the decoder computes in: a float32 input would carry the whole decoder up with it
        return out.astype(self.proj2.weight.dtype)
