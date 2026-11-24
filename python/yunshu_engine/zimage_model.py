"""Z-Image model: Qwen3 text encoder and the DiT transformer (MLX-native)."""

from __future__ import annotations

import logging
import math

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Building blocks — MLX-native
# ═══════════════════════════════════════════════════════════════════════════════


class _RotaryEmbedding:
    """Precomputed RoPE for text encoder (Qwen3-style, rotate_half).

    Not an nn.Module — inv_freq is computed, not a learned parameter.
    """

    def __init__(self, dim: int, base: float = 1000000.0):
        self.inv_freq = 1.0 / (base ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))

    def __call__(
        self, x: mx.array, position_ids: mx.array
    ) -> tuple[mx.array, mx.array]:
        seq_len = position_ids.shape[-1]
        freqs = mx.outer(mx.arange(seq_len, dtype=mx.float32), self.inv_freq)
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos = mx.cos(emb)[None, :, :]
        sin = mx.sin(emb)[None, :, :]
        return cos.astype(x.dtype), sin.astype(x.dtype)


class _TextMLP(nn.Module):
    """SwiGLU MLP for text encoder (gate * up → down)."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TextAttention(nn.Module):
    """GQA attention for text encoder with QK norm and RoPE."""

    def __init__(
        self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_kv_groups = num_heads // num_kv_heads
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)

    def __call__(
        self, x: mx.array, mask: mx.array | None, pos_emb: tuple | None
    ) -> mx.array:
        B, S, _ = x.shape
        q = self.q_proj(x).reshape(B, S, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(B, S, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(B, S, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if pos_emb is not None:
            q, k = self._apply_rope(q, k, *pos_emb)
        if self.num_kv_groups > 1:
            k = mx.repeat(k, self.num_kv_groups, axis=2)
            v = mx.repeat(v, self.num_kv_groups, axis=2)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out)

    @staticmethod
    def _apply_rope(q, k, cos, sin):
        cos = mx.expand_dims(cos, axis=2)
        sin = mx.expand_dims(sin, axis=2)

        def rotate_half(x):
            d = x.shape[-1] // 2
            return mx.concatenate([-x[..., d:], x[..., :d]], axis=-1)

        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class _TextEncoderLayer(nn.Module):
    """Transformer block for text encoder (pre-norm, GQA, SwiGLU)."""

    def __init__(
        self, hidden_size, num_heads, num_kv_heads, intermediate_size, head_dim, eps
    ):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=eps)
        self.self_attn = _TextAttention(hidden_size, num_heads, num_kv_heads, head_dim)
        self.mlp = _TextMLP(hidden_size, intermediate_size)

    def __call__(self, x, mask, pos_emb):
        r = x
        x = r + self.self_attn(self.input_layernorm(x), mask, pos_emb)
        r = x
        x = r + self.mlp(self.post_attention_layernorm(x))
        return x


class TextEncoder(nn.Module):
    """Qwen3-based text encoder for Z-Image.

    Returns second-to-last hidden state.
    """

    def __init__(
        self,
        vocab_size=151936,
        hidden_size=2560,
        num_layers=36,
        num_heads=32,
        num_kv_heads=8,
        intermediate_size=9728,
        head_dim=128,
        rope_theta=1000000.0,
        eps=1e-6,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = [
            _TextEncoderLayer(
                hidden_size, num_heads, num_kv_heads, intermediate_size, head_dim, eps
            )
            for _ in range(num_layers)
        ]
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.rotary_emb = _RotaryEmbedding(dim=head_dim, base=rope_theta)

    def __call__(
        self, input_ids: mx.array, attention_mask: mx.array | None = None
    ) -> mx.array:
        B, S = input_ids.shape
        h = self.embed_tokens(input_ids).astype(mx.float32)
        pos_ids = mx.broadcast_to(mx.arange(S, dtype=mx.int32)[None, :], (B, S))
        pos_emb = self.rotary_emb(h, pos_ids)
        causal = self._causal_mask(S, h.dtype)
        if attention_mask is not None:
            pad = mx.where(
                attention_mask[:, None, None, :] == 1,
                mx.zeros((B, 1, 1, S), dtype=h.dtype),
                mx.full((B, 1, 1, S), float("-inf"), dtype=h.dtype),
            )
            causal = causal + pad
        all_hidden = [h]
        for layer in self.layers:
            h = layer(h, causal, pos_emb)
            all_hidden.append(h)
        # Return second-to-last layer output
        return all_hidden[-2]

    @staticmethod
    def _causal_mask(seq_len, dtype):
        idx = mx.arange(seq_len, dtype=mx.int32)
        mask = idx[:, None] >= idx[None, :]
        return mx.where(
            mask,
            mx.zeros((seq_len, seq_len), dtype=dtype),
            mx.full((seq_len, seq_len), float("-inf"), dtype=dtype),
        )[None, None, :, :]


# ── Transformer components ──


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward for transformer blocks (w1*silu*w3 → w2)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x):
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class DiTAttention(nn.Module):
    """Multi-head attention with QK norm and 3D RoPE for DiT."""

    def __init__(self, dim, n_heads, qk_norm=True, eps=1e-5):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim**-0.5
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)  # Was [nn.Linear], now flat
        if qk_norm:
            self.norm_q = nn.RMSNorm(self.head_dim, eps=eps)
            self.norm_k = nn.RMSNorm(self.head_dim, eps=eps)
        else:
            self.norm_q = None
            self.norm_k = None

    def __call__(self, x, mask=None, freqs_cis=None):
        B, S, _ = x.shape
        q = self.to_q(x).reshape(B, S, self.n_heads, self.head_dim)
        k = self.to_k(x).reshape(B, S, self.n_heads, self.head_dim)
        v = self.to_v(x).reshape(B, S, self.n_heads, self.head_dim)
        if self.norm_q is not None:
            q = self.norm_q(q)
            k = self.norm_k(k)
        if freqs_cis is not None:
            q = self._apply_rotary(q, freqs_cis)
            k = self._apply_rotary(k, freqs_cis)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        attn_mask = None
        if mask is not None:
            attn_mask = mx.where(
                mask[:, None, None, :], mx.array(0.0), mx.array(float("-inf"))
            )
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=attn_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.to_out(out)

    @staticmethod
    def _apply_rotary(x, freqs_cis):
        B, S, H, D = x.shape
        x = x.reshape(B, S, H, D // 2, 2)
        fc = mx.expand_dims(mx.expand_dims(freqs_cis, 0), 2)
        xr, xi = x[..., 0], x[..., 1]
        cr, ci = fc[..., 0], fc[..., 1]
        out = mx.stack([xr * cr - xi * ci, xr * ci + xi * cr], axis=-1)
        return out.reshape(B, S, H, D)


class _TransformerBlock(nn.Module):
    """Main DiT block with adaLN modulation."""

    def __init__(self, dim, n_heads, eps=1e-5, qk_norm=True):
        super().__init__()
        self.attention = DiTAttention(dim, n_heads, qk_norm, eps)
        self.feed_forward = SwiGLUFFN(dim, int(dim / 3 * 8))
        self.attention_norm1 = nn.RMSNorm(dim, eps=eps)
        self.attention_norm2 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=eps)
        self.adaLN_modulation = nn.Linear(min(dim, 256), 4 * dim, bias=True)

    def __call__(self, x, attn_mask, freqs_cis, t_emb):
        mod = mx.expand_dims(self.adaLN_modulation(t_emb), axis=1)
        s_msa, g_msa, s_mlp, g_mlp = mx.split(mod, 4, axis=2)
        s_msa = 1.0 + s_msa
        s_mlp = 1.0 + s_mlp
        g_msa = mx.tanh(g_msa)
        g_mlp = mx.tanh(g_mlp)
        x = x + g_msa * self.attention_norm2(
            self.attention(self.attention_norm1(x) * s_msa, attn_mask, freqs_cis)
        )
        x = x + g_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * s_mlp))
        return x


class _ContextBlock(nn.Module):
    """Context refiner block (no adaLN, no timestep conditioning)."""

    def __init__(self, dim, n_heads, eps=1e-5, qk_norm=True):
        super().__init__()
        self.attention = DiTAttention(dim, n_heads, qk_norm, eps)
        self.feed_forward = SwiGLUFFN(dim, int(dim / 3 * 8))
        self.attention_norm1 = nn.RMSNorm(dim, eps=eps)
        self.attention_norm2 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=eps)

    def __call__(self, x, attn_mask, freqs_cis):
        x = x + self.attention_norm2(
            self.attention(self.attention_norm1(x), attn_mask, freqs_cis)
        )
        x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        return x


class _TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding → MLP."""

    def __init__(self, out_size: int, mid_size: int = 1024, freq_size: int = 256):
        super().__init__()
        self.freq_size = freq_size
        self.linear1 = nn.Linear(freq_size, mid_size, bias=True)
        self.linear2 = nn.Linear(mid_size, out_size, bias=True)

    def __call__(self, t: mx.array) -> mx.array:
        t_freq = self._sinusoidal(t, self.freq_size)
        return self.linear2(nn.silu(self.linear1(t_freq)))

    @staticmethod
    def _sinusoidal(t: mx.array, dim: int, max_period: float = 10000.0) -> mx.array:
        half = dim // 2
        freqs = mx.exp(
            -math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / half
        )
        args = t[:, None].astype(mx.float32) * freqs[None]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
        if dim % 2:
            emb = mx.concatenate([emb, mx.zeros_like(emb[:, :1])], axis=-1)
        return emb


class _FinalLayer(nn.Module):
    """adaLN-modulated final projection layer."""

    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Linear(min(hidden_size, 256), hidden_size, bias=True)

    def __call__(self, x, c):
        scale = 1.0 + self.adaLN_modulation(nn.silu(c))
        scale = mx.expand_dims(scale, axis=1)
        x = self.norm(x) * scale
        return self.linear(x)


class _RopeEmbedder:
    """3D RoPE precomputed frequencies for spatial + temporal positions."""

    def __init__(self, theta=256.0, axes_dims=None, axes_lens=None):
        axes_dims = axes_dims or [32, 48, 48]
        axes_lens = axes_lens or [1536, 512, 512]
        self.axes_dims = axes_dims
        self.freqs_cis = []
        for d, e in zip(axes_dims, axes_lens, strict=False):
            freqs = 1.0 / (theta ** (mx.arange(0, d, 2, dtype=mx.float32) / d))
            t = mx.arange(e, dtype=mx.float32)
            f = mx.outer(t, freqs)
            self.freqs_cis.append(mx.stack([mx.cos(f), mx.sin(f)], axis=-1))

    def __call__(self, ids: mx.array) -> mx.array:
        result = []
        for i in range(len(self.axes_dims)):
            idx = ids[:, i].astype(mx.int32)
            result.append(self.freqs_cis[i][idx])
        return mx.concatenate(result, axis=1)


class ZImageTransformer(nn.Module):
    """Full Z-Image DiT transformer with noise/context refiners."""

    def __init__(
        self,
        patch_size=2,
        f_patch_size=1,
        in_channels=16,
        dim=3840,
        n_layers=30,
        n_refiner_layers=2,
        n_heads=30,
        norm_eps=1e-5,
        qk_norm=True,
        cap_feat_dim=2560,
        rope_theta=256.0,
        t_scale=1000.0,
        axes_dims=None,
        axes_lens=None,
    ):
        super().__init__()
        axes_dims = axes_dims or [32, 48, 48]
        axes_lens = axes_lens or [1536, 512, 512]
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.f_patch_size = f_patch_size
        self.dim = dim
        self.n_heads = n_heads
        self.t_scale = t_scale

        key = f"{patch_size}-{f_patch_size}"
        embed_dim = f_patch_size * patch_size * patch_size * in_channels
        self._embed_key = key
        # Store as direct attribute with the key name (e.g., all_x_embedder_2_1)
        # so MLX load_weights can find them by name pattern "all_x_embedder.2-1.*"
        self.all_x_embedder = nn.Linear(embed_dim, dim, bias=True)
        self.all_final_layer = _FinalLayer(dim, embed_dim)

        self.t_embedder = _TimestepEmbedder(out_size=min(dim, 256), mid_size=1024)

        # Use named sub-modules instead of list for MLX weight loading
        class _CapEmbedder(nn.Module):
            def __init__(self, feat_dim, dim, eps):
                super().__init__()
                self.norm = nn.RMSNorm(feat_dim, eps=eps)
                self.proj = nn.Linear(feat_dim, dim, bias=True)

        self.cap_embedder = _CapEmbedder(cap_feat_dim, dim, norm_eps)
        self.x_pad_token = mx.zeros((1, dim))
        self.cap_pad_token = mx.zeros((1, dim))

        self.noise_refiner = [
            _TransformerBlock(dim, n_heads, norm_eps, qk_norm)
            for _ in range(n_refiner_layers)
        ]
        self.context_refiner = [
            _ContextBlock(dim, n_heads, norm_eps, qk_norm)
            for _ in range(n_refiner_layers)
        ]
        self.layers = [
            _TransformerBlock(dim, n_heads, norm_eps, qk_norm) for _ in range(n_layers)
        ]
        self.rope_embedder = _RopeEmbedder(
            theta=rope_theta, axes_dims=axes_dims, axes_lens=axes_lens
        )

    def __call__(
        self,
        x,
        timestep,
        sigmas,
        cap_feats,
        controlnet=None,
        control_image=None,
        control_scale=1.0,
    ):
        # Time embedding
        if not isinstance(timestep, mx.array):
            if isinstance(timestep, int):
                sigma_t = sigmas[timestep].reshape((1,))
                timestep = mx.ones_like(sigma_t) - sigma_t
            else:
                timestep = mx.array(timestep, dtype=mx.float32)
        if timestep.ndim == 0:
            timestep = timestep.reshape((1,))
        t_emb = self.t_embedder(timestep.astype(mx.float32) * self.t_scale)

        # Patchify
        x_emb, cap_emb, x_size, x_pos, cap_pos, x_pad, cap_pad = self._patchify(
            x, cap_feats
        )

        # Image embedding
        x_emb = self.all_x_embedder(x_emb)
        x_emb = mx.where(x_pad[:, None], self.x_pad_token, x_emb)
        x_freqs = self.rope_embedder(x_pos)
        x_mask = mx.ones((1, x_emb.shape[0]), dtype=mx.bool_)
        x_emb = mx.expand_dims(x_emb, axis=0)

        # ControlNet refiner stage — runs on the PRE-noise_refiner x_emb: embed
        # the 33-ch control context (patchified like the image → 132), run the 2
        # control_noise_refiner blocks → refiner_hints
        # (added into the main noise_refiner below) + the processed control_context.
        refiner_hints = layer_hints = mapping = control_context = None
        if controlnet is not None and control_image is not None:
            c_img, _, _, _, _, c_pad, _ = self._patchify(control_image, cap_feats)
            c_emb = controlnet.control_x_embedder(c_img)
            c_emb = mx.where(c_pad[:, None], self.x_pad_token, c_emb)
            c_emb = mx.expand_dims(c_emb, axis=0)
            refiner_hints, control_context = controlnet.forward_refiner(
                c_emb, x_emb, x_freqs, x_mask, t_emb
            )
            mapping = controlnet.control_layers_mapping

        # Noise refiner (+ controlnet refiner hints)
        for j, layer in enumerate(self.noise_refiner):
            x_emb = layer(x_emb, x_mask, x_freqs, t_emb)
            if refiner_hints is not None and j < len(refiner_hints):
                x_emb = x_emb + refiner_hints[j] * control_scale

        # Caption embedding
        cap_emb = self.cap_embedder.proj(self.cap_embedder.norm(cap_emb))
        cap_emb = mx.where(cap_pad[:, None], self.cap_pad_token, cap_emb)
        cap_freqs = self.rope_embedder(cap_pos)
        cap_mask = mx.ones((1, cap_emb.shape[0]), dtype=mx.bool_)
        cap_emb = mx.expand_dims(cap_emb, axis=0)

        # Context refiner
        for layer in self.context_refiner:
            cap_emb = layer(cap_emb, cap_mask, cap_freqs)

        # Unify and main layers
        x_len = x_emb.shape[1]
        unified = mx.concatenate([x_emb, cap_emb], axis=1)
        unified_freqs = mx.concatenate([x_freqs, cap_freqs], axis=0)
        unified_mask = mx.ones((1, unified.shape[1]), dtype=mx.bool_)

        # ControlNet layer hints (computed once over the pre-loop unified)
        if control_context is not None:
            layer_hints = controlnet.forward_layers(
                control_context, unified, cap_emb, unified_freqs, unified_mask, t_emb
            )

        for i, layer in enumerate(self.layers):
            unified = layer(unified, unified_mask, unified_freqs, t_emb)
            if layer_hints is not None and i in mapping:
                unified = unified + layer_hints[mapping[i]] * control_scale

        # Final layer and unpatchify
        unified = self.all_final_layer(unified, t_emb)
        output = self._unpatchify(unified[0, :x_len], x_size)
        return -output

    def _patchify(self, image, cap_feats):
        pH = pW = self.patch_size
        pF = self.f_patch_size

        # Caption padding to multiple of 32
        cap_len = cap_feats.shape[0]
        cap_pad_len = (-cap_len) % 32
        cap_pos = self._coord_grid((cap_len + cap_pad_len, 1, 1), (1, 0, 0)).reshape(
            -1, 3
        )
        cap_pad_mask = mx.concatenate(
            [
                mx.zeros((cap_len,), dtype=mx.bool_),
                mx.ones((cap_pad_len,), dtype=mx.bool_),
            ]
        )
        if cap_pad_len > 0:
            cap_padded = mx.concatenate(
                [cap_feats, mx.repeat(cap_feats[-1:], cap_pad_len, axis=0)], axis=0
            )
        else:
            cap_padded = cap_feats

        # Image patchification
        C, F, H, W = image.shape
        image_size = (F, H, W)
        Ft, Ht, Wt = F // pF, H // pH, W // pW
        img = image.reshape(C, Ft, pF, Ht, pH, Wt, pW)
        img = img.transpose(1, 3, 5, 2, 4, 6, 0)
        img = img.reshape(Ft * Ht * Wt, pF * pH * pW * C)

        # Image padding to multiple of 32
        img_len = img.shape[0]
        img_pad_len = (-img_len) % 32
        img_pos = self._coord_grid(
            (Ft, Ht, Wt), (cap_len + cap_pad_len + 1, 0, 0)
        ).reshape(-1, 3)
        if img_pad_len > 0:
            img_pos = mx.concatenate(
                [img_pos, mx.zeros((img_pad_len, 3), dtype=mx.int32)], axis=0
            )
            img = mx.concatenate(
                [img, mx.repeat(img[-1:], img_pad_len, axis=0)], axis=0
            )
        img_pad_mask = mx.concatenate(
            [
                mx.zeros((img_len,), dtype=mx.bool_),
                mx.ones((img_pad_len,), dtype=mx.bool_),
            ]
        )

        return img, cap_padded, image_size, img_pos, cap_pos, img_pad_mask, cap_pad_mask

    def _unpatchify(self, x, size):
        pH = pW = self.patch_size
        pF = self.f_patch_size
        F, H, W = size
        ori_len = (F // pF) * (H // pH) * (W // pW)
        x = x[:ori_len].reshape(
            F // pF, H // pH, W // pW, pF, pH, pW, self.out_channels
        )
        x = x.transpose(6, 0, 3, 1, 4, 2, 5)
        return x.reshape(self.out_channels, F, H, W)

    @staticmethod
    def _coord_grid(size, start=None):
        start = start or tuple(0 for _ in size)
        axes = [
            mx.arange(x0, x0 + span, dtype=mx.int32)
            for x0, span in zip(start, size, strict=False)
        ]
        grids = mx.meshgrid(*axes, indexing="ij")
        return mx.stack(grids, axis=-1)
