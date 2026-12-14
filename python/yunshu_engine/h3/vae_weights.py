# Upstream (derived): PipeNetwork/minimax-h3-mlx (Apache-2.0) minimax_h3_mlx/load.py (b2f7e4d)
"""Loaders for the MiniMax-H3 video and audio VAEs from Yunshu's single-file checkpoints.

Each checkpoint is one safetensors file. Its configuration is not a ``config.json``: it is a JSON
string in the safetensors ``__metadata__`` header, under ``minimax_h3_video_vae`` or
``minimax_h3_audio_vae``. :func:`read_vae_metadata` parses that header with the standard library
only, so the metadata can be inspected without MLX. The loaders read the same metadata through
``mx.load(..., return_metadata=True)``.

Modified for Yunshu: the loading logic of upstream ``load_video_vae`` and ``load_audio_vae`` is kept,
but the configuration comes from the safetensors metadata rather than ``config.json`` /
``metadata.json`` / ``source/config.json``, and the checkpoint's ``latents_mean`` / ``latents_std``
tensors are skipped (they live in the config, not the module tree). Strict key checking always
raises ``KeyError``. MLX and the model modules are imported inside the functions, so
:func:`read_vae_metadata` is importable without MLX. Upstream is Apache-2.0.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .audio_vae import AudioVAE
    from .video_vae import VideoVAE

VIDEO_META_KEY = "minimax_h3_video_vae"
AUDIO_META_KEY = "minimax_h3_audio_vae"

# Tensors the checkpoint carries that are not module parameters. The mask token is the
# masked-autoencoding buffer that the decoder never reads.
_VIDEO_SKIP_KEYS = ("decoder.mask_token", "latents_mean", "latents_std")
_AUDIO_SKIP_KEYS = ("latents_mean", "latents_std")


def read_vae_metadata(path: str | Path) -> dict[str, Any]:
    """Return the safetensors ``__metadata__`` of ``path`` with each JSON value decoded.

    Reads only the header (an 8-byte little-endian length, then the JSON header), so no tensor
    data is touched and MLX is not needed. A file without metadata returns an empty dict.
    """
    with open(path, "rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(header_len))
    raw = header.get("__metadata__", {})
    return {key: json.loads(value) for key, value in raw.items()}


def _config_entry(
    metadata: dict[str, Any], key: str, path: str | Path
) -> dict[str, Any]:
    """Pull one JSON config out of the metadata returned by ``mx.load``."""
    if key not in metadata:
        raise KeyError(
            f"{path}: safetensors metadata has no '{key}' entry (found {sorted(metadata)})."
        )
    value = metadata[key]
    return json.loads(value) if isinstance(value, str) else dict(value)


def _raise_on_mismatch(
    name: str, expected: set[str], loaded: set[str], unexpected: list[str]
) -> None:
    missing = sorted(expected - loaded)
    if missing or unexpected:
        raise KeyError(
            f"{name} mismatch: {len(missing)} missing (e.g. {missing[:4]}), "
            f"{len(unexpected)} unexpected (e.g. {sorted(unexpected)[:4]})."
        )


def load_video_vae(path: str | Path) -> VideoVAE:
    """Load the video VAE from one safetensors file (``minimax_h3_video_vae_*.safetensors``).

    The tensors use the original CompVis-style names, which the port reproduces. Only the
    convolution weights move: torch stores ``(C_out, C_in, kD, kH, kW)`` and MLX wants
    ``(C_out, kD, kH, kW, C_in)``. Each 5-D tensor is transposed on the CPU stream, one at a time,
    to stay clear of the Metal command-buffer deadline.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    from .tensors import load_tensors_with_metadata
    from .video_vae import VideoVAE, VideoVAEConfig

    weights, metadata = load_tensors_with_metadata(path)
    wrapper = _config_entry(metadata, VIDEO_META_KEY, path)
    source = wrapper["source_config"]
    ch = source["ch"]
    config = VideoVAEConfig(
        in_channels=source["in_channels"],
        out_channels=source["out_ch"],
        latent_channels=source["z_channels"],
        block_out_channels=tuple(ch * m for m in source["ch_mult"]),
        layers_per_block=source["num_res_blocks"],
        spatial_downsample_factors=tuple(source["space_down"]),
        temporal_downsample_factors=tuple(source["time_down"]),
        decoder_num_layers=source["vit_decoder_kwargs"]["num_layers"],
        decoder_num_attention_heads=source["vit_decoder_kwargs"]["heads"],
        decoder_attention_head_dim=source["vit_decoder_kwargs"]["dim_head"],
        decoder_rope_theta=source["vit_decoder_kwargs"]["rope_theta"],
        decoder_rope_dim_ratio=source["vit_decoder_kwargs"]["rope_dim_ratio"],
        clip_length=wrapper.get("vae_clip_length", 17),
        token_drop=wrapper.get("vae_token_drop", 3),
        latents_mean=tuple(wrapper.get("latents_mean", ())),
        latents_std=tuple(wrapper.get("latents_std", ())),
    )
    model = VideoVAE(config)
    expected = {
        key
        for key, _ in cast("list[tuple[str, Any]]", tree_flatten(model.parameters()))
    }

    loaded: dict[str, Any] = {}
    unexpected: list[str] = []
    for key, tensor in weights.items():
        if key in _VIDEO_SKIP_KEYS:
            continue
        if key not in expected:
            unexpected.append(key)
            continue
        if tensor.ndim == 5:
            # Channels-last conv weights, materialized one at a time on the CPU stream.
            with mx.stream(mx.cpu):
                tensor = mx.contiguous(tensor.transpose(0, 2, 3, 4, 1))
                mx.eval(tensor)
        loaded[key] = tensor

    _raise_on_mismatch("Video VAE", expected, set(loaded), unexpected)
    model.update(tree_unflatten(list(loaded.items())))
    mx.eval(model.parameters())
    return model


def load_audio_vae(path: str | Path) -> AudioVAE:
    """Load the audio VAE from one safetensors file (``minimax_h3_audio_vae_*.safetensors``).

    Weight norm is folded here if the file stores ``weight_g`` / ``weight_v`` pairs: the effective
    weight is ``g * v / ||v||`` with the norm taken over every axis but the first. The released
    checkpoint already holds plain ``weight`` tensors, so the fold is not triggered for it. The
    ``.filter`` buffers are recomputed by ``kaiser_sinc_filter1d`` and are skipped. Torch 3-D conv
    weights are transposed to MLX layout, as are the 3-D ``.alpha`` tensors.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    from .audio_vae import AudioVAE, AudioVAEConfig
    from .tensors import load_tensors_with_metadata

    raw, metadata = load_tensors_with_metadata(path)
    wrapper = _config_entry(metadata, AUDIO_META_KEY, path)
    kwargs = wrapper["kwargs"]
    config = AudioVAEConfig(
        encoder_dim=kwargs["encoder_dim"],
        encoder_rates=tuple(kwargs["encoder_rates"]),
        latent_dim=kwargs["latent_dim"],
        latent_channels=kwargs["vae_latent_channels"],
        decoder_dim=kwargs["decoder_dim"],
        decoder_rates=tuple(kwargs["decoder_rates"]),
        sampling_rate=kwargs["sample_rate"],
        latents_mean=tuple(wrapper.get("latents_mean", ())),
        latents_std=tuple(wrapper.get("latents_std", ())),
    )
    model = AudioVAE(config)
    expected = {
        key
        for key, _ in cast("list[tuple[str, Any]]", tree_flatten(model.parameters()))
    }

    weights: dict[str, Any] = {}
    unexpected: list[str] = []
    for key, tensor in raw.items():
        if key in _AUDIO_SKIP_KEYS:
            continue
        if key.endswith(".filter"):
            continue  # recomputed by kaiser_sinc_filter1d
        if key.endswith(".weight_v"):
            base = key[: -len("_v")]
            g = raw[f"{base}_g"]
            v = tensor
            norm = mx.sqrt(
                mx.sum(mx.square(v.reshape(v.shape[0], -1)), axis=1)
            ).reshape(-1, 1, 1)
            tensor = g * v / norm
            key = base
        elif key.endswith(".weight_g"):
            continue

        if key not in expected:
            unexpected.append(key)
            continue

        if key.endswith(".weight") and tensor.ndim == 3:
            # Transposed convs are stored (C_in, C_out, kL); plain convs (C_out, C_in, kL).
            tensor = (
                tensor.transpose(1, 2, 0)
                if ".ups." in key
                else tensor.transpose(0, 2, 1)
            )
        elif key.endswith(".alpha") and tensor.ndim == 3:
            tensor = tensor.transpose(0, 2, 1)  # (1, C, 1) -> (1, 1, C)

        weights[key] = tensor

    _raise_on_mismatch("Audio VAE", expected, set(weights), unexpected)
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    return model
