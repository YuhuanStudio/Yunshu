# Upstream (derived): huggingface/diffusers (Apache-2.0) src/diffusers/models/transformers/transformer_minimax_h3.py (396d7a46)
"""MiniMax-H3 diffusion transformer in MLX: one 50-block stack over a single packed sequence
``[text | target audio | target video]`` with full self-attention (no mask, no cross-attention).

Checkpoint = the original-layout 8-bit file (``blocks.N.attn.qkv_proj``, ``mlp.fc1`` = [gate; up], ``adaln_proj.linear``,
``video_patch_proj`` ...), group-quantized wherever the file says so. What differs from the PyTorch model:

* **Run-wise modulation.** The reference gathers AdaLN parameters per row (``index_select``). A text-to-video sequence is
  three contiguous runs, so the modulation is applied per run by broadcasting; no (S, 5376) gather is materialised.
* **Modulation is precomputed.** ``adaln_proj`` reads only the timestep embedding (13.8 GB of q8 weights, 27 % of the
  model, ~0 FLOPs): ``precompute`` evaluates every step's modulation once and ``drop_adaln`` frees those weights, so the
  resident DiT is the 20.5 GB trunk.
* **Stepped forward.** ``forward_stepped`` is a generator: it yields every ``blocks_per_slice`` blocks so the engine can
  run a main-LLM decode round between two slices of one denoise step.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map, tree_unflatten

from .tensors import load_tensors

MODALITIES = 3
ADALN_EXPAND = 6


@dataclass(frozen=True)
class DiTConfig:
    hidden: int = 5376
    layers: int = 50
    refiner_layers: int = 2
    heads: int = 56
    head_dim: int = 128
    ffn: int = 14336
    video_channels: int = 24
    audio_channels: int = 32
    patch: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_hidden: int = 5376
    time_dim: int = 2688
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    eps: float = 1e-5

    @property
    def video_patch_dim(self) -> int:
        return self.video_channels * self.patch[0] * self.patch[1] * self.patch[2]

    @classmethod
    def from_json(cls, cfg: dict) -> DiTConfig:
        return cls(
            hidden=cfg["hidden_size"],
            layers=cfg["num_layers"],
            refiner_layers=cfg["token_refiner_num_layers"],
            heads=cfg["num_attention_heads"],
            head_dim=cfg["attention_head_dim"],
            ffn=cfg["ffn_hidden_size"],
            video_channels=cfg["latents_dim"],
            audio_channels=cfg["audio_latents_dim"],
            patch=tuple(cfg["patch_size"]),
            text_dim=cfg["text_dim"],
            freq_dim=cfg["timestep_input_dim"],
            time_hidden=cfg["time_embed_hidden_size"],
            time_dim=cfg["time_embed_dim"],
            rope_freq_dim=cfg["rope_inv_freq_len"],
            eps=cfg["norm_eps"],
        )


def rope_tables(position_ids: np.ndarray, cfg: DiTConfig) -> tuple[mx.array, mx.array]:
    """(S, 3) positions -> cos / sin (S, 2*3*rope_freq_dim) float32. One ``inv_freq`` shared by the (t, h, w) axes."""
    n = cfg.rope_freq_dim
    inv = 1.0 / (cfg.rope_theta ** (np.arange(0, 2 * n, 2, dtype=np.float32) / (2 * n)))
    freqs = (
        position_ids.astype(np.float32)[:, :, None] * inv[None, None, :]
    )  # (S, 3, n)
    freqs = np.concatenate([freqs[:, 0], freqs[:, 1], freqs[:, 2]], axis=-1)
    freqs = np.concatenate([freqs, freqs], axis=-1)
    return mx.array(np.cos(freqs)), mx.array(np.sin(freqs))


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x: (S, H, D). Rotate the leading ``cos.shape[-1]`` channels of each head (rotate-half), pass the rest."""
    r = cos.shape[-1]
    rot, keep = x[..., :r], x[..., r:]
    x1, x2 = rot[..., : r // 2], rot[..., r // 2 :]
    rotated = mx.concatenate([-x2, x1], axis=-1)
    c, s = cos[:, None, :].astype(x.dtype), sin[:, None, :].astype(x.dtype)
    return mx.concatenate([rot * c + rotated * s, keep], axis=-1)


_apply_rope_compiled = mx.compile(apply_rope)

Run = tuple[
    int, int, int
]  # (start row, end row, modality tag) of a contiguous run of the packed sequence


def _modulate(h: mx.array, runs: list[tuple[int, int, mx.array, mx.array]]) -> mx.array:
    """``h * (1 + scale) + shift`` per run; ``runs`` carry (start, end, shift (D,), scale (D,))."""
    return mx.concatenate([h[a:b] * (1.0 + sc) + sh for a, b, sh, sc in runs], axis=0)


def _gate(x: mx.array, y: mx.array, runs: list[tuple[int, int, mx.array]]) -> mx.array:
    return mx.concatenate([x[a:b] + g * y[a:b] for a, b, g in runs], axis=0)


class Attention(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        inner = cfg.heads * cfg.head_dim
        self.heads, self.head_dim, self.eps = cfg.heads, cfg.head_dim, cfg.eps
        self.qkv_proj = nn.Linear(cfg.hidden, inner * 3, bias=False)
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.eps)
        self.out_proj = nn.Linear(inner, cfg.hidden, bias=False)

    def __call__(self, x: mx.array, rope: tuple[mx.array, mx.array] | None) -> mx.array:
        s = x.shape[0]
        q, k, v = mx.split(self.qkv_proj(x), 3, axis=-1)
        shape = (s, self.heads, self.head_dim)
        q = mx.fast.rms_norm(q.reshape(shape), self.q_norm.weight, self.eps)
        k = mx.fast.rms_norm(k.reshape(shape), self.k_norm.weight, self.eps)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v.reshape(shape)))
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=None
        )
        return self.out_proj(out[0].transpose(1, 0, 2).reshape(s, -1))


class MLP(nn.Module):
    """SwiGLU; ``fc1`` emits [gate; up] (first half is the gate)."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden, cfg.ffn * 2, bias=False)
        self.fc2 = nn.Linear(cfg.ffn, cfg.hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g, up = mx.split(self.fc1(x), 2, axis=-1)
        return self.fc2(nn.silu(g) * up)


class RefinerBlock(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.attn = Attention(cfg)
        self.norm2 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.mlp = MLP(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x), None)
        return x + self.mlp(self.norm2(x))


class TokenRefiner(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.blocks = [RefinerBlock(cfg) for _ in range(cfg.refiner_layers)]
        self.final_norm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)

    def __call__(self, x: mx.array) -> mx.array:
        for b in self.blocks:
            x = b(x)
        return cast("mx.array", self.final_norm(x))


class AdaLN(nn.Module):
    """``linear(silu(temb))`` (the silu runs at the time embedder's float32, the projection at its own dtype)."""

    def __init__(self, cfg: DiTConfig, out: int):
        super().__init__()
        self.linear = nn.Linear(cfg.time_dim, out, bias=True)

    def __call__(self, temb: mx.array) -> mx.array:
        return self.linear(nn.silu(temb).astype(mx.bfloat16))


class Block(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.eps = cfg.eps
        self.norm1 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.attn = Attention(cfg)
        self.norm2 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.mlp = MLP(cfg)
        self.adaln_proj = AdaLN(cfg, ADALN_EXPAND * cfg.hidden * MODALITIES)

    def __call__(
        self, x: mx.array, mod: tuple[mx.array, ...], runs: list[Run], rope
    ) -> mx.array:
        """``mod`` = the six (n_timesteps * 3, hidden) tables; ``runs`` = (start, end, table row) per contiguous run."""
        sh_a, sc_a, g_a, sh_m, sc_m, g_m = mod
        h = mx.fast.rms_norm(x, self.norm1.weight, self.eps)
        h = _modulate(h, [(a, b, sh_a[r], sc_a[r]) for a, b, r in runs])
        x = _gate(x, self.attn(h, rope), [(a, b, g_a[r]) for a, b, r in runs])
        h = mx.fast.rms_norm(x, self.norm2.weight, self.eps)
        h = _modulate(h, [(a, b, sh_m[r], sc_m[r]) for a, b, r in runs])
        return _gate(x, self.mlp(h), [(a, b, g_m[r]) for a, b, r in runs])

    def modulation(self, temb: mx.array) -> tuple[mx.array, ...]:
        m = self.adaln_proj(temb).reshape(-1, ADALN_EXPAND * self.norm1.weight.shape[0])
        return tuple(mx.split(m, ADALN_EXPAND, axis=-1))


class TimeEmbedder(nn.Module):
    """Sinusoidal (cos | sin) embedding then a 2-layer MLP, float32."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.freq_dim = cfg.freq_dim
        self.proj_in = nn.Linear(cfg.freq_dim, cfg.time_hidden)
        self.proj_out = nn.Linear(cfg.time_hidden, cfg.time_dim)

    def __call__(self, t: mx.array) -> mx.array:
        half = self.freq_dim // 2
        freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
        args = t.astype(mx.float32)[:, None] * freqs
        return self.proj_out(
            nn.silu(self.proj_in(mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)))
        )


class FinalLayer(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.eps = cfg.eps
        self.norm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.adaln_proj = AdaLN(cfg, 2 * cfg.hidden)
        self.video_out = nn.Linear(cfg.hidden, cfg.video_patch_dim)
        self.audio_out = nn.Linear(cfg.hidden, cfg.audio_channels)


class MiniMaxH3(nn.Module):
    def __init__(self, cfg: DiTConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or DiTConfig()
        self.video_patch_proj = nn.Linear(cfg.video_patch_dim, cfg.hidden)
        self.audio_patch_proj = nn.Linear(cfg.audio_channels, cfg.hidden)
        self.condition_proj = nn.Linear(cfg.text_dim, cfg.hidden)
        self.time_embedder = TimeEmbedder(cfg)
        self.token_refiner = TokenRefiner(cfg)
        self.blocks = [Block(cfg) for _ in range(cfg.layers)]
        self.final_layer = FinalLayer(cfg)
        self._streamer: BlockStreamer | None = None
        self._plans: (
            list[tuple[list[tuple[mx.array, ...]], mx.array, mx.array]] | None
        ) = None

    # -- modulation precompute -------------------------------------------------------------------------------

    def precompute(self, timesteps: list[np.ndarray]) -> None:
        """For every step: all blocks' six modulation tables and the final shift / scale (bf16, tiny). One entry per
        element of ``timesteps`` (the step's distinct timestep values, sorted)."""
        # One batch for every step: the 13.8 GB of AdaLN weights are read once, not once per step.
        counts = [len(t) for t in timesteps]
        temb = self.time_embedder(mx.array(np.concatenate(timesteps)))
        if self._streamer is None:
            per_block = [
                b.modulation(temb) for b in self.blocks
            ]  # 50 x 6 tables of (3 * sum(counts), hidden)
        else:  # the AdaLN weights of one block at a time, straight from the file
            per_block = []
            lazy = self._streamer.open()
            for i, b in enumerate(self.blocks):
                b.adaln_proj.update(
                    tree_unflatten(
                        list(
                            self._streamer.take(lazy, f"blocks.{i}.adaln_proj.").items()
                        )
                    )
                )
                tables = b.modulation(temb)
                mx.eval(list(tables))
                _blank(b.adaln_proj)
                per_block.append(tables)
        shift, scale = mx.split(self.final_layer.adaln_proj(temb), 2, axis=-1)
        mx.eval([m for blk in per_block for m in blk], shift, scale)
        plans, a = [], 0
        for n in counts:
            mods = [
                tuple(m[a * MODALITIES : (a + n) * MODALITIES] for m in blk)
                for blk in per_block
            ]
            plans.append((mods, shift[a : a + n], scale[a : a + n]))
            a += n
        mx.eval(
            [m for p in plans for blk in p[0] for m in blk],
            [p[1] for p in plans],
            [p[2] for p in plans],
        )
        self._plans = plans

    def drop_adaln(self) -> None:
        """Free the 13.8 GB of per-block AdaLN weights (valid only after ``precompute`` for every step)."""
        if self._plans is None:
            raise RuntimeError("precompute() first")
        for b in self.blocks:
            b.adaln_proj = None  # type: ignore[assignment]
        self.final_layer.adaln_proj = None  # type: ignore[assignment]

    # -- forward ---------------------------------------------------------------------------------------------

    def refine_text(self, text_states: mx.array) -> mx.array:
        """(T, 5120) -> (T, hidden): condition projection + the 2-block token refiner (once per request)."""
        return self.token_refiner(self.condition_proj(text_states.astype(mx.bfloat16)))

    def embed(
        self, video_rows: mx.array, audio_rows: mx.array, text: mx.array
    ) -> mx.array:
        """Packed [text | audio | video] bf16 stream from the three row groups."""
        v = self.video_patch_proj(video_rows.astype(mx.float32)).astype(text.dtype)
        a = self.audio_patch_proj(audio_rows.astype(mx.float32)).astype(text.dtype)
        return mx.concatenate([text, a, v], axis=0)

    def forward_stepped(
        self,
        step: int,
        x: mx.array,
        runs: list[Run],
        timestep_index: np.ndarray,
        rope: tuple[mx.array, mx.array],
        *,
        n_text: int,
        n_audio: int,
        blocks_per_slice: int = 0,
    ) -> Generator[None, None, tuple[mx.array, mx.array]]:
        """One DiT evaluation. ``x`` is the embedded packed sequence (S, hidden); ``runs`` the (start, end, tag)
        runs; ``timestep_index`` (S,) the per-row index into this step's distinct timesteps. Yields after every
        ``blocks_per_slice`` blocks (0 = never); returns (video velocity rows, audio velocity rows)."""
        if self._plans is None:
            raise RuntimeError("precompute() first")
        mods, f_shift, f_scale = self._plans[step]
        # table row of a run = timestep_index of its first row * 3 + tag (a run has one timestep by construction)
        table_runs = [
            (a, b, int(timestep_index[a]) * MODALITIES + tag) for a, b, tag in runs
        ]
        streamer = self._streamer
        if (
            streamer is not None
        ):  # weights of block i + 1 are read from the file while block i computes
            lazy = streamer.open()
            nxt = streamer.take(lazy, "blocks.0.", skip="adaln_proj.")
            mx.async_eval(list(nxt.values()))
        for i, blk in enumerate(self.blocks):
            if streamer is not None:
                cur = nxt
                if i + 1 < len(self.blocks):
                    nxt = streamer.take(lazy, f"blocks.{i + 1}.", skip="adaln_proj.")
                    mx.async_eval(list(nxt.values()))
                blk.update(tree_unflatten(list(cur.items())))
                del cur
            x = blk(x, mods[i], table_runs, rope)
            pause = (
                bool(blocks_per_slice)
                and (i + 1) % blocks_per_slice == 0
                and i + 1 < len(self.blocks)
            )
            if streamer is not None:
                mx.eval(x)
                _blank(blk)
            elif pause:
                mx.eval(x)
            if pause:
                yield
        fin_runs = [
            (a, b, f_shift[int(timestep_index[a])], f_scale[int(timestep_index[a])])
            for a, b, _ in runs
        ]
        h = _modulate(
            mx.fast.rms_norm(x, self.final_layer.norm.weight, self.final_layer.eps),
            fin_runs,
        )
        h = h.astype(mx.float32)
        video = self.final_layer.video_out(h[n_text + n_audio :])
        audio = self.final_layer.audio_out(h[n_text : n_text + n_audio])
        mx.eval(video, audio)
        return video, audio


def _blank(module: nn.Module) -> None:
    """Drop every parameter array of ``module`` (replaced by a one-element placeholder) so its buffers are freed."""
    module.update(tree_map(lambda a: mx.zeros((1,), a.dtype), module.parameters()))


class BlockStreamer:
    """Reads one DiT block's weights from the checkpoint file at a time (SSD streaming).

    ``open`` maps the file (lazy arrays, no data read); ``take`` pops one prefix out of that mapping so an evaluated
    array is not kept alive by the mapping itself. The forward pass starts the read of block i + 1 with ``mx.async_eval``
    (a file load runs on the CPU stream, beside the GPU work of block i), so the SSD time hides behind compute whenever a
    block takes longer than its 400 MB read (about 70 ms at 6 GB/s)."""

    def __init__(self, path: str) -> None:
        self.path = path

    def open(self) -> dict[str, mx.array]:
        return load_tensors(self.path)

    @staticmethod
    def take(
        lazy: dict[str, mx.array], prefix: str, skip: str = ""
    ) -> dict[str, mx.array]:
        keys = [
            k
            for k in lazy
            if k.startswith(prefix) and not (skip and k[len(prefix) :].startswith(skip))
        ]
        return {k[len(prefix) :]: lazy.pop(k) for k in keys}
