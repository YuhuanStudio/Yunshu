"""Z-Image VAE: decoder, encoder and the tiled VAE wrapper (MLX-native)."""

from __future__ import annotations

import logging

import mlx.core as mx
import mlx.nn as nn
import numpy as np

logger = logging.getLogger(__name__)

# ── VAE Decoder ──


class _ResnetBlock2D(nn.Module):
    """ResNet block: GroupNorm → SiLU → Conv → GroupNorm → SiLU → Conv + shortcut."""

    def __init__(self, in_ch, out_ch, use_conv_shortcut=False):
        super().__init__()
        self.norm1 = nn.GroupNorm(
            32, in_ch, eps=1e-6, affine=True, pytorch_compatible=True
        )
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(
            32, out_ch, eps=1e-6, affine=True, pytorch_compatible=True
        )
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        if use_conv_shortcut or in_ch != out_ch:
            self.conv_shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1)
        else:
            self.conv_shortcut = None

    def __call__(self, x):
        # x is (B, C, H, W) in NCHW
        x_nhwc = x.transpose(0, 2, 3, 1)
        h = self.norm1(x_nhwc)
        h = nn.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = nn.silu(h)
        h = self.conv2(h)
        shortcut = x_nhwc
        if self.conv_shortcut is not None:
            shortcut = self.conv_shortcut(x_nhwc)
        return (shortcut + h).transpose(0, 3, 1, 2)


class _VAEAttention(nn.Module):
    """Self-attention in VAE mid-block."""

    def __init__(self, channels=512):
        super().__init__()
        self.group_norm = nn.GroupNorm(
            32, channels, eps=1e-6, affine=True, pytorch_compatible=True
        )
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.Linear(channels, channels)

    def __call__(self, x):
        # x: (B, C, H, W)
        xw = x.transpose(0, 2, 3, 1)
        B, H, W, C = xw.shape
        h = self.group_norm(xw)
        q = self.to_q(h).reshape(B, H * W, 1, C).transpose(0, 2, 1, 3)
        k = self.to_k(h).reshape(B, H * W, 1, C).transpose(0, 2, 1, 3)
        v = self.to_v(h).reshape(B, H * W, 1, C).transpose(0, 2, 1, 3)
        scale = 1.0 / mx.sqrt(mx.array(C, dtype=mx.float32))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
        out = out.transpose(0, 2, 1, 3).reshape(B, H, W, C)
        out = self.to_out(out)
        return (xw + out).transpose(0, 3, 1, 2)


class _UpSampler(nn.Module):
    """Nearest-neighbor 2x upsample + conv."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )

    def __call__(self, x):
        xw = x.transpose(0, 2, 3, 1)
        B, H, W, C = xw.shape
        xw = mx.broadcast_to(xw[:, :, None, :, None, :], (B, H, 2, W, 2, C))
        xw = xw.reshape(B, H * 2, W * 2, C)
        out = self.conv(xw)
        return out.transpose(0, 3, 1, 2)


class _UpDecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_layers=3, add_upsample=True):
        super().__init__()
        self.resnets = []
        for i in range(num_layers):
            use_sc = (i == 0) and (in_ch != out_ch)
            self.resnets.append(
                _ResnetBlock2D(
                    in_ch if i == 0 else out_ch, out_ch, use_conv_shortcut=use_sc
                )
            )
        # Must be named "upsamplers" as list to match safetensors key structure
        self.upsamplers = [_UpSampler(out_ch, out_ch)] if add_upsample else None

    def __call__(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                x = upsampler(x)
        return x


class _UNetMidBlock(nn.Module):
    def __init__(self, channels=512):
        super().__init__()
        self.attentions = [_VAEAttention(channels)]
        self.resnets = [
            _ResnetBlock2D(channels, channels),
            _ResnetBlock2D(channels, channels),
        ]

    def __call__(self, x):
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        x = self.resnets[1](x)
        return x


class VAEDecoder(nn.Module):
    """Z-Image VAE decoder: ConvIn → MidBlock → 4 UpBlocks → ConvOut."""

    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(16, 512, kernel_size=3, stride=1, padding=1)
        self.mid_block = _UNetMidBlock(512)
        self.up_blocks = [
            _UpDecoderBlock(512, 512, 3, add_upsample=True),
            _UpDecoderBlock(512, 512, 3, add_upsample=True),
            _UpDecoderBlock(512, 256, 3, add_upsample=True),
            _UpDecoderBlock(256, 128, 3, add_upsample=False),
        ]
        self.conv_norm_out = nn.GroupNorm(
            32, 128, eps=1e-6, affine=True, pytorch_compatible=True
        )
        self.conv_out = nn.Conv2d(128, 3, kernel_size=3, stride=1, padding=1)

    def __call__(self, latents):
        # latents: (B, 16, H, W) in NCHW — conv weights are already OIHW
        h = self.conv_in(latents.transpose(0, 2, 3, 1)).transpose(0, 3, 1, 2)
        h = self.mid_block(h)
        for block in self.up_blocks:
            h = block(h)
        h = self.conv_norm_out(h.transpose(0, 2, 3, 1))
        h = nn.silu(h)
        h = self.conv_out(h)
        return h.transpose(0, 3, 1, 2)


def cosine_ramp(n: int) -> np.ndarray:
    """Cosine blending ramp for tiled VAE overlap regions."""
    if n <= 0:
        return np.zeros((0,), dtype=np.float32)
    t = np.linspace(0.0, 1.0, num=n, dtype=np.float32)
    return 0.5 - 0.5 * np.cos(t * np.pi)


class VAE:
    """VAE wrapper with scaling constants and optional encoder."""

    scaling_factor = 0.3611
    shift_factor = 0.1159

    def __init__(self, decoder: VAEDecoder, encoder: VAEEncoder | None = None):
        self.decoder = decoder
        self.encoder = encoder

    def decode(self, latents: mx.array) -> mx.array:
        # latents shape: (C, F, H, W) or (C, H, W)
        # Squeeze the F dimension if present
        if latents.ndim == 4:
            # (C, F, H, W) → (C, H, W)
            latents = latents[:, 0, :, :]
        elif latents.ndim == 5:
            # (B, C, F, H, W) → (B, C, H, W)
            latents = latents[:, :, 0, :, :]
        scaled = (latents / self.scaling_factor) + self.shift_factor
        # Add batch dim: (C, H, W) → (1, C, H, W)
        if scaled.ndim == 3:
            scaled = mx.expand_dims(scaled, axis=0)
        decoded = self.decoder(scaled)
        return decoded

    def encode(self, image: mx.array) -> mx.array:
        """Encode image to latent space using the VAE encoder.

        Args:
            image: (1, 3, H, W) float image in [-1, 1].

        Returns:
            latents: (16, H/8, W/8) scaled latent representation.
        """
        if self.encoder is None:
            raise RuntimeError("VAE encoder not loaded")
        mean, logvar = self.encoder(image)
        # Sample from the posterior: z = mean + std * noise
        std = mx.exp(0.5 * logvar)
        noise = mx.random.normal(shape=mean.shape, dtype=mean.dtype)
        z = mean + std * noise
        # Scale latents: (scaling_factor * (z - shift_factor))
        z = self.scaling_factor * (z - self.shift_factor)
        # Remove batch dim → (16, H/8, W/8)
        return z[0]

    def encode_deterministic(self, image: mx.array) -> mx.array:
        """Encode image to latents deterministically (use mean only, no sampling).

        Args:
            image: (1, 3, H, W) float image in [-1, 1].

        Returns:
            latents: (16, H/8, W/8) scaled latent representation.
        """
        if self.encoder is None:
            raise RuntimeError("VAE encoder not loaded")
        mean, _logvar = self.encoder(image)
        z = self.scaling_factor * (mean - self.shift_factor)
        return z[0]

    def decode_tiled(
        self,
        latents: mx.array,
        tile_size_px: int = 512,
        overlap_px: int = 64,
    ) -> mx.array:
        """Decode latents in tiles to reduce peak memory for large images.

        Splits the latent spatial grid into overlapping tiles, decodes each
        tile independently, then blends the outputs with cosine weighting in
        the overlap regions.

        Args:
            latents: (C, F, H, W) or (C, H, W) latent tensor.
            tile_size_px: Maximum output pixel dimension per tile.
            overlap_px: Overlap in output pixels between adjacent tiles.

        Returns:
            (1, 3, H_out, W_out) decoded image.
        """
        # Normalize to (C, F, H_lat, W_lat)
        if latents.ndim == 3:
            latents = latents[:, np.newaxis, :, :]
        C, F, H_lat, W_lat = latents.shape
        scale = 8
        H_out = H_lat * scale
        W_out = W_lat * scale

        tile_lat_h = max(1, tile_size_px // scale)
        tile_lat_w = max(1, tile_size_px // scale)
        ov_lat_h = max(0, min(overlap_px // scale, tile_lat_h - 1))
        ov_lat_w = max(0, min(overlap_px // scale, tile_lat_w - 1))

        # If the image fits in one tile, just decode normally
        if H_lat <= tile_lat_h and W_lat <= tile_lat_w:
            return self.decode(latents)

        stride_h = max(1, tile_lat_h - ov_lat_h)
        stride_w = max(1, tile_lat_w - ov_lat_w)

        ramp_h = cosine_ramp(overlap_px)
        ramp_w = cosine_ramp(overlap_px)

        out_np = np.zeros((H_out, W_out, 3), dtype=np.float32)
        count_np = np.zeros((H_out, W_out, 1), dtype=np.float32)

        for y_lat in range(0, H_lat, stride_h):
            y_lat_end = min(y_lat + tile_lat_h, H_lat)
            for x_lat in range(0, W_lat, stride_w):
                x_lat_end = min(x_lat + tile_lat_w, W_lat)

                # Skip sliver tiles
                if (y_lat > 0 and (y_lat_end - y_lat) <= ov_lat_h) or (
                    x_lat > 0 and (x_lat_end - x_lat) <= ov_lat_w
                ):
                    continue

                tile_lat = latents[:, :, y_lat:y_lat_end, x_lat:x_lat_end]
                decoded_tile = self.decode(tile_lat)
                tile_np = np.array(decoded_tile.astype(mx.float32))[0].transpose(
                    1, 2, 0
                )

                y_out = y_lat * scale
                x_out = x_lat * scale
                y_out_end = y_lat_end * scale
                x_out_end = x_lat_end * scale

                eff_h = min(y_out_end - y_out, tile_np.shape[0], H_out - y_out)
                eff_w = min(x_out_end - x_out, tile_np.shape[1], W_out - x_out)
                tile_np = tile_np[:eff_h, :eff_w, :]

                ov_h_out = max(0, min(overlap_px, eff_h - 1))
                ov_w_out = max(0, min(overlap_px, eff_w - 1))

                wh = np.ones((eff_h,), dtype=np.float32)
                ww = np.ones((eff_w,), dtype=np.float32)

                if ov_h_out > 0:
                    if y_lat > 0:
                        wh[:ov_h_out] = ramp_h[:ov_h_out]
                    if y_lat_end < H_lat:
                        wh[-ov_h_out:] = 1.0 - ramp_h[:ov_h_out]
                if ov_w_out > 0:
                    if x_lat > 0:
                        ww[:ov_w_out] = ramp_w[:ov_w_out]
                    if x_lat_end < W_lat:
                        ww[-ov_w_out:] = 1.0 - ramp_w[:ov_w_out]

                w2d = wh[:, None] * ww[None, :]
                out_np[y_out : y_out + eff_h, x_out : x_out + eff_w, :] += (
                    tile_np * w2d[:, :, None]
                )
                count_np[y_out : y_out + eff_h, x_out : x_out + eff_w, :] += w2d[
                    :, :, None
                ]

        out_np = out_np / np.clip(count_np, 1e-6, None)
        out_chw = out_np.transpose(2, 0, 1)
        return mx.array(out_chw[None, ...])

    def encode_tiled(
        self,
        image: mx.array,
        tile_size_px: int = 512,
        overlap_px: int = 64,
    ) -> mx.array:
        """Encode image in tiles to reduce peak memory.

        Args:
            image: (1, 3, H, W) float image in [-1, 1].
            tile_size_px: Maximum input pixel dimension per tile.
            overlap_px: Overlap in input pixels between adjacent tiles.

        Returns:
            (16, H/8, W/8) scaled latent representation.
        """
        if self.encoder is None:
            raise RuntimeError("VAE encoder not loaded")

        B, C_in, H, W = image.shape
        scale = 8
        H_lat = (H + scale - 1) // scale
        W_lat = (W + scale - 1) // scale

        tile_lat_h = max(1, tile_size_px // scale)
        tile_lat_w = max(1, tile_size_px // scale)
        ov_lat_h = max(0, min(overlap_px // scale, tile_lat_h - 1))
        ov_lat_w = max(0, min(overlap_px // scale, tile_lat_w - 1))

        if tile_size_px >= H and tile_size_px >= W:
            return self.encode_deterministic(image)

        stride_h = max(1, tile_lat_h - ov_lat_h)
        stride_w = max(1, tile_lat_w - ov_lat_w)

        ramp_h = cosine_ramp(ov_lat_h)
        ramp_w = cosine_ramp(ov_lat_w)

        out_np = np.zeros((H_lat, W_lat, 16), dtype=np.float32)
        count_np = np.zeros((H_lat, W_lat, 1), dtype=np.float32)

        for y_lat in range(0, H_lat, stride_h):
            y_lat_end = min(y_lat + tile_lat_h, H_lat)
            for x_lat in range(0, W_lat, stride_w):
                x_lat_end = min(x_lat + tile_lat_w, W_lat)

                if (y_lat > 0 and (y_lat_end - y_lat) <= ov_lat_h) or (
                    x_lat > 0 and (x_lat_end - x_lat) <= ov_lat_w
                ):
                    continue

                y_in = y_lat * scale
                x_in = x_lat * scale
                y_in_end = min(y_lat_end * scale, H)
                x_in_end = min(x_lat_end * scale, W)

                tile_img = image[:, :, y_in:y_in_end, x_in:x_in_end]
                mean, _logvar = self.encoder(tile_img)
                z = self.scaling_factor * (mean - self.shift_factor)
                enc_np = np.array(z.astype(mx.float32))[0].transpose(1, 2, 0)

                eff_h = min(y_lat_end - y_lat, enc_np.shape[0], H_lat - y_lat)
                eff_w = min(x_lat_end - x_lat, enc_np.shape[1], W_lat - x_lat)
                enc_np = enc_np[:eff_h, :eff_w, :]

                ov_h = max(0, min(ov_lat_h, eff_h - 1))
                ov_w = max(0, min(ov_lat_w, eff_w - 1))

                wh = np.ones((eff_h,), dtype=np.float32)
                ww = np.ones((eff_w,), dtype=np.float32)

                if ov_h > 0:
                    if y_lat > 0:
                        wh[:ov_h] = ramp_h[:ov_h]
                    if y_lat_end < H_lat:
                        wh[-ov_h:] = 1.0 - ramp_h[:ov_h]
                if ov_w > 0:
                    if x_lat > 0:
                        ww[:ov_w] = ramp_w[:ov_w]
                    if x_lat_end < W_lat:
                        ww[-ov_w:] = 1.0 - ramp_w[:ov_w]

                w2d = wh[:, None] * ww[None, :]
                out_np[y_lat : y_lat + eff_h, x_lat : x_lat + eff_w, :] += (
                    enc_np * w2d[:, :, None]
                )
                count_np[y_lat : y_lat + eff_h, x_lat : x_lat + eff_w, :] += w2d[
                    :, :, None
                ]

        out_np = out_np / np.clip(count_np, 1e-6, None)
        out_chw = out_np.transpose(2, 0, 1)
        return mx.array(out_chw)


# ── VAE Encoder ──


class _DownSampler(nn.Module):
    """Strided 2x downsampler: pad + Conv2d(stride=2)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=0)

    def __call__(self, x):
        x = mx.pad(x, ((0, 0), (0, 0), (0, 1), (0, 1)))
        xw = x.transpose(0, 2, 3, 1)
        out = self.conv(xw)
        return out.transpose(0, 3, 1, 2)


class _DownEncoderBlock(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, num_layers: int = 2, add_downsample: bool = True
    ):
        super().__init__()
        self.resnets = []
        for i in range(num_layers):
            use_sc = (i == 0) and (in_ch != out_ch)
            self.resnets.append(
                _ResnetBlock2D(
                    in_ch if i == 0 else out_ch,
                    out_ch,
                    use_conv_shortcut=use_sc,
                )
            )
        self.downsamplers = [_DownSampler(out_ch)] if add_downsample else None

    def __call__(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsamplers is not None:
            for ds in self.downsamplers:
                x = ds(x)
        return x


class VAEEncoder(nn.Module):
    """Z-Image VAE encoder: ConvIn → 4 DownBlocks → MidBlock → ConvOut.

    Outputs 32 channels (2 × 16 latent), split into mean and logvar for
    the KL posterior.  8x spatial downsample (3 stride-2 convs).
    """

    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, 128, kernel_size=3, stride=1, padding=1)
        self.down_blocks = [
            _DownEncoderBlock(128, 128, 2, add_downsample=True),
            _DownEncoderBlock(128, 256, 2, add_downsample=True),
            _DownEncoderBlock(256, 512, 2, add_downsample=True),
            _DownEncoderBlock(512, 512, 2, add_downsample=False),
        ]
        self.mid_block = _UNetMidBlock(512)
        self.conv_norm_out = nn.GroupNorm(
            32, 512, eps=1e-6, affine=True, pytorch_compatible=True
        )
        self.conv_out = nn.Conv2d(512, 32, kernel_size=3, stride=1, padding=1)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Encode image → (mean, logvar) in latent space.

        Args:
            x: (B, 3, H, W) float image in [-1, 1].

        Returns:
            mean: (B, 16, H/8, W/8)
            logvar: (B, 16, H/8, W/8)
        """
        x = x.transpose(0, 2, 3, 1)
        h = self.conv_in(x).transpose(0, 3, 1, 2)
        for block in self.down_blocks:
            h = block(h)
        h = self.mid_block(h)
        h = self.conv_norm_out(h.transpose(0, 2, 3, 1))
        h = nn.silu(h)
        h = self.conv_out(h).transpose(0, 3, 1, 2)
        # Split 32-ch output into mean + logvar (each 16 ch)
        mean, logvar = mx.split(h, 2, axis=1)
        return mean, logvar
