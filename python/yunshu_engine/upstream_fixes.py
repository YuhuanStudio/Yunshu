# Patches upstream (MIT): mlx-vlm gemma4 Gemma4Processor.apply_chat_template (Blaizzy/mlx-vlm 0.8.1; tracked in vendor.json).
# Patches upstream (MIT): mlx-vlm hy_v4/indexer.py _partition_scores (Blaizzy/mlx-vlm 0.8.1; tracked in vendor.json).
# Patches upstream (MIT): mlx-vlm gemma3 LanguageModel.sanitize, qwen3_next Qwen3NextGatedDeltaNet.__call__ and minicpm3
# MiniCPM3Model.__call__ differ from the text library (mlx-lm) and from the reference models; tracked in vendor.json.
"""Fixes of five mlx-vlm text classes that every text-only checkpoint now loads through (one loading path).

Found by the text-family sweep (tests/unit/test_text_family_sweep.py) on the M3, 11-28; each is the first differing op between
mlx-vlm's class and the text library's, and the text library is the one that matches the reference model:

* ``gemma3``: ``LanguageModel.sanitize`` guards the tied-head copy with the key ``lm_head.weight`` while the keys are
  ``language_model.lm_head.weight`` there, so it always overwrote a shipped (untied) head with the embedding. The fix keeps a shipped head.
* ``qwen3_next``: q / k are L2-normalized with ``rms_norm`` eps 1e-6; the reference l2norm adds its eps to the SUM of squares, so
  ``rms_norm`` (a mean) takes ``eps * head_dim**-1`` (what the text library's ``normalize_qk`` does).
* ``kimi_linear``: the same q / k norm eps as ``qwen3_next`` (mlx-vlm's qwen3_5 already has it fixed: ``eps = 1e-6 / head_dim``).
* ``lfm2_moe``: the MoE block routes with a softmax and adds the expert bias to the weights, and drops ``routed_scaling_factor``; the
  reference (HF Lfm2Moe, the text library) uses sigmoid gates, the bias only for selection, then the scaling factor.
* ``minicpm3``: ``MiniCPM3Model`` multiplies by ``scale_emb`` only when the caller passes embeddings; token ids (every decode step) were
  embedded unscaled.

Each wrapper is installed once per process before a checkpoint of the family is built and undone by ``uninstall`` (install_registry).
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

from yunshu_engine.kernels import install_registry

from .kernels.patching import PatchSet

logger = logging.getLogger(__name__)
_PATCHES = PatchSet()
_FLAG = "_yunshu_upstream_fix"


def sanitize_gemma3(orig):
    """``LanguageModel.sanitize`` that copies the embedding into the head only when the checkpoint ships no head."""

    def sanitize(self, weights):
        shipped = any(k.endswith("lm_head.weight") for k in weights)
        if shipped:
            # the upstream body adds the tied copy under a key that is always absent: hand it a dict that already holds the
            # embedding under the head key, then restore the shipped head over it
            head_keys = [k for k in weights if k.endswith("lm_head.weight")]
            saved = {k: weights[k] for k in head_keys}
            out = orig(self, weights)
            out.update(saved)
            return out
        return orig(self, weights)

    return sanitize


def qwen3_next_call(language_module):
    """The upstream ``Qwen3NextGatedDeltaNet.__call__`` with the reference q / k normalization eps."""
    mx = language_module.mx
    nn = language_module.nn
    gated_delta_update = language_module.gated_delta_update

    def __call__(self, inputs, mask=None, cache: Any = None):
        B, S, _ = inputs.shape
        q, k, v, z, b, a = self.fix_query_key_value_ordering(
            self.in_proj_qkvz(inputs), self.in_proj_ba(inputs)
        )
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )
        mixed_qkv = mx.concatenate(
            [q.reshape(B, S, -1), k.reshape(B, S, -1), v.reshape(B, S, -1)], axis=-1
        )
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                strict=True,
            )
        ]
        state = cache[1] if cache else None
        inv_scale = k.shape[-1] ** -0.5
        # the reference l2norm eps is added to sum(x^2); rms_norm adds it to mean(x^2)
        rms_eps = 1e-6 * inv_scale**2
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
        out, state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            mask,
            use_kernel=not self.training,
        )
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))

    return __call__


def kimi_linear_call(language_module):
    """The upstream ``KimiDeltaAttention.__call__`` with the reference q / k normalization eps (same as qwen3_next)."""
    mx = language_module.mx
    gated_delta_update = language_module.gated_delta_update

    def __call__(self, x, mask=None, cache: Any = None):
        B, T, _ = x.shape
        dtype = x.dtype
        if cache is not None:
            q_state, k_state, v_state, ssm_state = cache
            lengths = cache.lengths
        else:
            q_state = k_state = v_state = ssm_state = None
            lengths = None
        if q_state is None:
            s = mx.zeros((B, self.conv_kernel - 1, self.projection_dim), dtype=dtype)
            q_state = k_state = v_state = s
        q_conv, q_state = self.q_conv(self.q_proj(x), q_state, mask, lengths)
        k_conv, k_state = self.k_conv(self.k_proj(x), k_state, mask, lengths)
        v_conv, v_state = self.v_conv(self.v_proj(x), v_state, mask, lengths)
        if cache is not None:
            cache[0] = q_state
            cache[1] = k_state
            cache[2] = v_state
        q = q_conv.reshape(B, T, self.num_heads, self.head_dim)
        k = k_conv.reshape(B, T, self.num_heads, self.head_dim)
        v = v_conv.reshape(B, T, self.num_heads, self.head_dim)
        inv_scale = self.scale
        # the reference l2norm eps is added to sum(x^2); rms_norm adds it to mean(x^2)
        rms_eps = 1e-6 * inv_scale**2
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
        a_logits = self.f_b_proj(self.f_a_proj(x)).reshape(
            B, T, self.num_heads, self.head_dim
        )
        b_logits = self.b_proj(x).reshape(B, T, self.num_heads)
        out, ssm_state = gated_delta_update(
            q, k, v, a_logits, b_logits, self.A_log.reshape(self.num_heads, 1),
            self.dt_bias.reshape(self.num_heads, self.head_dim),
            state=ssm_state, mask=mask, use_kernel=not self.training,
        )  # fmt: skip
        if cache is not None:
            cache[3] = ssm_state
            cache.advance(T)
        gate = self.g_b_proj(self.g_a_proj(x)).reshape(
            B, T, self.num_heads, self.head_dim
        )
        out = (
            self.o_norm(out.reshape(B, T, self.num_heads, self.head_dim))
            * mx.sigmoid(gate)
        ).reshape(B, T, -1)
        return self.o_proj(out)

    return __call__


def lfm2_moe_init(orig):
    """``Lfm2MoeSparseMoeBlock.__init__`` that also keeps the config's ``routed_scaling_factor`` (upstream reads none)."""

    def __init__(self, args):
        orig(self, args)
        self.routed_scaling_factor = getattr(args, "routed_scaling_factor", 1.0)

    return __init__


def lfm2_moe_call(language_module):
    """The Lfm2Moe reference routing (sigmoid gates; the expert bias only picks the experts, the weights are the unbiased scores, then
    ``routed_scaling_factor``), as the text library does. Upstream applies a softmax and adds the bias to the weights."""
    mx = language_module.mx

    def __call__(self, x):
        routing_weights = mx.sigmoid(self.gate(x))
        k = self.top_k
        if self.use_expert_bias:
            scores_for_routing = routing_weights.astype(mx.float32) + self.expert_bias
            inds = mx.argpartition(scores_for_routing, kth=-k, axis=-1)[..., -k:]
        else:
            inds = mx.argpartition(routing_weights, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(routing_weights, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-6)
        scores = (scores * self.routed_scaling_factor).astype(x.dtype)
        y = self.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2)

    return __call__


def minicpm3_call(language_module):
    """The upstream ``MiniCPM3Model.__call__`` with ``scale_emb`` applied to token-id embeddings too."""
    create_attention_mask = language_module.create_attention_mask

    def __call__(self, inputs, mask=None, cache=None, inputs_embeds=None):
        h = (
            self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        ) * self.args.scale_emb
        if mask is None:
            mask = create_attention_mask(h, cache)
        if cache is None:
            cache = [None] * len(self.layers)
        for layer, c in zip(self.layers, cache, strict=False):
            h = layer(h, mask, c)
        return self.norm(h)

    return __call__


def install() -> list[str]:
    """Patch the three classes (idempotent). Returns the names patched."""
    done: list[str] = []
    for label, module_name, cls_name, attr in (
        ("gemma3", "mlx_vlm.models.gemma3.language", "LanguageModel", "sanitize"),
        (
            "qwen3_next",
            "mlx_vlm.models.qwen3_next.language",
            "Qwen3NextGatedDeltaNet",
            "__call__",
        ),
        (
            "kimi_linear",
            "mlx_vlm.models.kimi_linear.language",
            "KimiDeltaAttention",
            "__call__",
        ),
        (
            "lfm2_moe",
            "mlx_vlm.models.lfm2.language",
            "Lfm2MoeSparseMoeBlock",
            "__call__",
        ),
        ("minicpm3", "mlx_vlm.models.minicpm3.language", "MiniCPM3Model", "__call__"),
    ):
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, cls_name)
        except Exception as exc:  # the family is optional in this mlx-vlm build
            logger.debug("upstream fix %s skipped: %s", label, exc)
            continue
        if cls.__dict__.get(_FLAG):
            continue
        orig = cls.__dict__[attr]
        if label == "gemma3":
            new = sanitize_gemma3(orig)
        elif label == "qwen3_next":
            new = qwen3_next_call(module)
        elif label == "kimi_linear":
            new = kimi_linear_call(module)
        elif label == "lfm2_moe":
            new = lfm2_moe_call(module)
            _PATCHES.setattr(cls, "__init__", lfm2_moe_init(cls.__dict__["__init__"]))
        else:
            new = minicpm3_call(module)
        _PATCHES.setattr(cls, attr, new)
        _PATCHES.setattr(cls, _FLAG, True)
        done.append(label)
    return done


def uninstall() -> None:
    _PATCHES.restore()


install_registry.register("upstream_fixes", uninstall, patches=_PATCHES)


_installed: set[str] = set()


def install_indexer_topk() -> bool:
    """mlx-vlm's hy_v4 sparse indexer selects its top-k inside ``mx.compile(shapeless=True)`` with ``argpartition(kth=-top_k)``.

    A shapeless graph keeps the ``kth`` it was first traced with (the negative index is made positive against the traced length), so at
    any other cache length it partitions at the wrong position: the returned "top-k" is not the top k, and which set it is depends on the
    first length the process ever saw (a plain generate and the engine, whose load probe traces other lengths first, disagree). The
    replacement is the same arithmetic without the compile (a handful of small ops per layer per step)."""
    if "hy_v4.indexer" in _installed:
        return False
    try:
        from mlx_vlm.models.hy_v4 import indexer
    except ImportError:
        return False
    import mlx.core as mx

    def _partition_scores(top_k, masked):
        def partition(q, k, weights, mask=None):
            scores = q @ k.swapaxes(-1, -2)
            scores = mx.maximum(scores, 0)
            scores = scores * weights.swapaxes(-1, -2)[..., None]
            scores = scores.sum(axis=1, keepdims=True)
            if masked:
                scores = mx.where(mask, scores, -float("inf"))
            return mx.argpartition(scores, kth=scores.shape[-1] - top_k, axis=-1)

        return partition

    _partition_scores.yunshu_fix = True  # type: ignore[attr-defined]
    indexer._partition_scores = _partition_scores
    _installed.add("hy_v4.indexer")
    logger.info(
        "hy_v4 indexer: top-k selection without the shapeless compile (its negative kth is fixed at the first traced length)"
    )
    return True


def install_gemma4_video_placeholders() -> bool:
    """mlx-vlm's ``Gemma4Processor.apply_chat_template`` rebuilds each message through prompt_utils, which keeps a video item only
    when a ``video=`` source is passed (and then adds every video to EVERY user turn); a sourceless ``{"type": "video"}`` part is
    dropped. The engine renders the prompt text from placeholders (the frames go to the processor separately), so every video was
    dropped from the prompt: the model never saw it (m3sweep 12-05, omni_video_in on gemma-4-e2b: an 18-token prompt, "please
    provide the video"). The fix, on a text-only render: each sourceless video part becomes a unique text marker, the original
    renders, and each marker is replaced by the processor's video token, so every video part yields exactly one token where it stood
    (earlier turns included)."""
    if "gemma4.video" in _installed:
        return False
    try:
        from mlx_vlm.models.gemma4 import processing_gemma4
    except ImportError:
        return False
    import uuid

    cls = processing_gemma4.Gemma4Processor
    orig = cls.__dict__["apply_chat_template"]

    def _sourceless_video(part) -> bool:
        return (
            isinstance(part, dict)
            and part.get("type") == "video"
            and not any(part.get(k) for k in ("video", "url", "path"))
        )

    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get("tokenize", False) or not isinstance(messages, list):
            return orig(self, messages, **kwargs)
        marker = f"<yunshu-video-{uuid.uuid4().hex}>"
        swapped, n = [], 0
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, list) and any(_sourceless_video(p) for p in content):
                parts = []
                for part in content:
                    if _sourceless_video(part):
                        parts.append({"type": "text", "text": marker})
                        n += 1
                    else:
                        parts.append(part)
                msg = {**msg, "content": parts}
            swapped.append(msg)
        if not n:
            return orig(self, messages, **kwargs)
        out = orig(self, swapped, **kwargs)
        if not isinstance(out, str) or out.count(marker) != n:
            raise ValueError(
                f"gemma4 chat template kept {out.count(marker) if isinstance(out, str) else 0} of {n} video placeholders"
            )
        return out.replace(marker, getattr(self, "video_token", "<|video|>"))

    _PATCHES.setattr(cls, "apply_chat_template", apply_chat_template)
    _installed.add("gemma4.video")
    return True


def install_for(model_type: object) -> list[str]:
    """Install the fixes the architecture ``model_type`` needs (before its classes run)."""
    done = []
    if model_type == "hy_v4" and install_indexer_topk():
        done.append("hy_v4.indexer")
    if (
        isinstance(model_type, str)
        and model_type.startswith("gemma4")
        and install_gemma4_video_placeholders()
    ):
        done.append("gemma4.video")
    return done
