# Upstream (MIT): filipstrand/mflux, the walk of VAEBlockDecoder.decode and of QwenImage21VAE's decoder, with a pause
# between their layers (tracked in vendor.json).
"""The VAE decode of a large picture, in parts and without changing it.

The same layers on the same values as the whole decode, evaluated one at a time. Only the mid block looks at the whole
picture (its attention), and it runs whole. Every later convolution needs one row beyond the rows it makes, so a layer
is computed in rows with that halo; a GroupNorm (Z-Image) takes its statistics over the whole picture first.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

#: input rows of one part of a Qwen layer (mflux's own strips for the other decoders are 128 rows too)
ROWS = 128


def _in_rows(
    part: Callable[..., mx.array],
    inputs: list[mx.array],
    halo: int,
    factor: int,
    tick: Callable[[], None],
) -> mx.array:
    """``part(*inputs)`` computed a few rows (axis 1) at a time. ``part`` must be local: an output row depends on at
    most ``halo`` input rows each side. ``factor`` output rows come from one input row."""
    height = inputs[0].shape[1]
    out = []
    for first in range(0, height, ROWS):
        a, b = max(first - halo, 0), min(first + ROWS + halo, height)
        rows = part(*(x[:, a:b] for x in inputs))
        top = (first - a) * factor
        kept = rows[:, top : top + (min(first + ROWS, height) - first) * factor]
        mx.eval(kept)
        out.append(kept)
        tick()
    if len(out) == 1:
        return out[0]
    joined = mx.concatenate(out, axis=1)
    mx.eval(joined)
    return joined


def _in_halo_rows(vae: Any, latents: mx.array, tick: Callable[[], None]) -> mx.array:
    x = vae._to_nhwc(latents)
    x = x * mx.array(vae._std, dtype=x.dtype) + mx.array(vae._mean, dtype=x.dtype)
    decoder = vae.decoder
    x = decoder.mid_block(decoder.conv_in(vae.post_quant_conv(x)))
    mx.eval(x)
    tick()
    for block in decoder.up_blocks:
        original = x
        for resnet in block.resnets:  # two 3x3 convolutions: a halo of two rows
            x = _in_rows(resnet, [x], 2, 1, tick)
        if block.upsampler is None:
            continue

        def up(rows: mx.array, before: mx.array, block: Any = block) -> mx.array:
            shortcut = block.avg_shortcut(before.transpose(0, 3, 1, 2))
            doubled: mx.array = block.upsampler(rows) + shortcut.transpose(0, 2, 3, 1)
            return doubled

        x = _in_rows(up, [x, original], 1, 2, tick)

    def out(rows: mx.array) -> mx.array:
        image: mx.array = decoder.conv_out(nn.silu(decoder.norm_out(rows)))
        return image

    image = _in_rows(out, [x], 1, 1, tick)
    return mx.clip(image, -1, 1).transpose(0, 3, 1, 2)[:, :, None]


def _by_strips(vae: Any, latents: mx.array, tick: Callable[[], None]) -> mx.array:
    """For a VAE of the diffusers layout: what mflux's own decode of it runs (``VAEBlockDecoder.decode`` with strips), with a ``tick`` after each layer."""
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder as Blocks

    if latents.ndim == 5:
        latents = latents[:, :, 0, :, :]
    latents = latents.astype(ModelConfig.precision)
    x = mx.transpose((latents / vae.scaling_factor) + vae.shift_factor, (0, 2, 3, 1))
    decoder = vae.decoder

    def done(value: mx.array) -> mx.array:
        tick()
        return value

    x = done(Blocks._evaluated(nn.Conv2d.__call__(Blocks._conv(decoder.conv_in), x)))
    x = done(Blocks._resnet(decoder.mid_block.resnets[0], x, True, False))
    for attention in decoder.mid_block.attentions:
        x = done(Blocks._attention(attention, x))
    x = done(Blocks._resnet(decoder.mid_block.resnets[1], x, True, False))
    for up_block in decoder.up_blocks:
        for resnet in up_block.resnets:
            x = done(Blocks._resnet(resnet, x, True, False))
        for upsampler in up_block.upsamplers or []:
            x = done(Blocks._upsample(upsampler, x, True))
    conv_out = Blocks._conv(decoder.conv_out)

    def last(source: Any, r0: int, r1: int, height: int) -> mx.array:
        rows: mx.array = Blocks._conv3x3_rows(conv_out, source, r0, r1, height)
        return rows

    norm = Blocks._norm(decoder.conv_norm_out)
    x = done(Blocks._map_rows(x, norm, last, True, norm_fp32=True))
    return mx.transpose(x, (0, 3, 1, 2))[:, :, None, :, :]


def in_parts(
    vae: Any, latents: mx.array, slice_s: float, pause: Callable[[], None]
) -> mx.array:
    """The decode of ``latents`` by the VAE of Qwen-Image or of Z-Image, ``pause()`` called between two parts once
    ``slice_s`` seconds of work have added up."""
    since = [time.perf_counter()]

    def tick() -> None:
        if time.perf_counter() - since[0] >= slice_s:
            pause()
            since[0] = time.perf_counter()

    walk = _by_strips if hasattr(vae, "decode_mode") else _in_halo_rows
    return walk(vae, latents, tick)
