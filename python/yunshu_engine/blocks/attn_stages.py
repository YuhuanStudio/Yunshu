"""GQA attention with optional stages (``staged_gqa``): the stages a family adds to plain GQA, declared by structure.

One block, not one per family. The stages (each present only when the module has it, in the position the module applies it):

- per-head norm BEFORE rope: ``q_norm`` / ``k_norm`` (Qwen3, Afmoe, Laguna, Step3p5)
- per-head norm AFTER rope: ``query_layernorm`` / ``key_layernorm`` (Hunyuan-v1)
- no rope: the module has none (``rope is None``, or no ``rope`` / ``rotary_emb`` attribute at all: global layers of Afmoe, NoPE layers)
- output gate: ``gate_proj`` (as wide as the merged heads, or one value per head) or ``g_proj`` (one value per head), multiplied
  into the attention output before ``o_proj``; the gate activation (sigmoid, or softplus in float32) is the one that makes
  the block reproduce the module on the bind probe
- ``attn_sub_norm``: a norm over the merged heads before ``o_proj`` (BitNet)
- ``v_norm``: a norm on the values before they enter the cache (Gemma-4); ``use_k_eq_v``: no ``v_proj``, the values are the raw keys
- one fused ``qkv_proj`` ([queries | keys | values], Phi-3) and an output projection named ``dense`` (Phi)
- the tuple call convention (a module whose ``__call__`` takes ``shared_kv``: Gemma-4 returns ``(output, (keys, values), offset)``)
  and ``SharedKVAttention`` (``kv_shared_attention``): a layer with queries and output only, reading the keys and values an earlier
  layer returned

The arithmetic is the module's own projections, norms, rope, cache and sdpa; ``native`` is the per-row call the generic layer
makes. The slot-KV ``__call__`` is not implemented (the dense layer lists this kind as unproven), and ``registry.bind`` refuses a
block whose ``native`` differs from the module's forward by more than ``ATTENTION_CHECK_RTOL``.
"""

from __future__ import annotations

import inspect
from typing import Any, ClassVar, Self, cast

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.mrope import rows_positions

from .attn_plain import head_counts
from .protocol import Invariance, KVSpec
from .registry import register
from .stage_names import (
    FUSED_QKV,
    GATES,
    OUT_PROJ,
    POST_NORMS,
    PRE_NORM_PAIRS,
    STAGE_NAMES,
    SUB_NORM,
    VALUE_NORM,
    first_of,
)


def _sigmoid(g: mx.array) -> mx.array:
    return mx.sigmoid(g)


def _softplus_f32(g: mx.array) -> mx.array:
    return cast(mx.array, nn.softplus(g.astype(mx.float32)))


GATE_ACTIVATIONS = (("sigmoid", _sigmoid), ("softplus_f32", _softplus_f32))


def has_rope(module: Any) -> Any:
    """The module's rope callable, or None. ``nn.Module`` is a dict: a parameterless RoPE is falsy, so test for None."""
    for name in ("rope", "rotary_emb"):
        rope = getattr(module, name, None)
        if rope is not None:
            return rope
    return None


_CALL_PARAMS = frozenset(
    (
        "self",
        "x",
        "hidden_states",
        "mask",
        "attention_mask",
        "cache",
        "position_ids",
        "shared_kv",
        "offset",
        # lfm3 (mlx-vlm 0.8.4): an optional chunked-window path for a call without mask or cache; the model's own forward
        # never passes it (it builds a windowed mask), and native() refuses a non-None value
        "sliding_window",
    )
)


def has_mrope(module: Any) -> bool:
    """The attention rotates q and k together with a multimodal rotary (``rotary_emb.apply_rotary(q, k, position_ids)`` or the precomputed
    ``position_embeddings`` (cos, sin)): Qwen2-VL, Qwen3-Omni. The model computes the positions of each row outside the layer."""
    rotary = getattr(module, "rotary_emb", None)
    if rotary is None or not hasattr(rotary, "apply_rotary"):
        return False
    try:
        return (
            "position_embeddings" in inspect.signature(type(module).__call__).parameters
        )
    except (TypeError, ValueError):
        return False


def call_refusal(module: Any) -> str | None:
    """Why the block's ``native`` call cannot stand for ``module(...)``: the module's call takes an argument the block does not pass (Qwen3-Omni's
    ``position_embeddings`` of a multimodal rotary, an attention scale). Read from the signature, so the module keeps its own forward instead of the
    served call failing (found by the Qwen3-Omni census run: the server did not load)."""
    try:
        params = inspect.signature(type(module).__call__).parameters
    except (TypeError, ValueError):
        return None
    allowed = _CALL_PARAMS | (
        {"position_embeddings"} if has_mrope(module) else frozenset()
    )
    extra = [
        n
        for n, p in params.items()
        if n not in allowed and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    ]
    return (
        f"{type(module).__name__} is called with {', '.join(extra)}, which the block does not take"
        if extra
        else None
    )


def _stack_offsets(offsets: list) -> Any:
    """One rope offset per row as a vector (the rows' scalar offsets, ints or 0-d arrays)."""
    if all(isinstance(o, int) for o in offsets):
        return mx.array(offsets)
    return mx.stack([mx.array(o) for o in offsets])


def staged_for(block: Any) -> StagedGQA:
    """The staged block of a plain / qk-norm block's module, built once per block (its arithmetic is the stage-free case)."""
    staged = block.__dict__.get("_staged")
    if staged is None:
        staged = block.__dict__["_staged"] = StagedGQA(block.module, block.index)
    return cast(StagedGQA, staged)


class StagedGQA:
    kind: ClassVar[str] = "staged_gqa"
    invariance: ClassVar[Invariance] = Invariance(False)
    computes: ClassVar[frozenset[str]] = STAGE_NAMES

    def __init__(self, module: Any, index: int = 0, gate_activation: str | None = None):
        self.module = module
        self.index = int(index)
        refusal = call_refusal(module)
        if refusal:
            raise ValueError(f"staged_gqa: {refusal}")
        self.scale = next(
            (
                v
                for v in (getattr(module, n, None) for n in ("scale", "sm_scale"))
                if v is not None
            ),
            None,
        )
        if (
            self.scale is None
            # the native call reads it; a module that scales inside its forward keeps that forward
        ):
            raise ValueError(
                "staged_gqa: the attention has no `scale` / `sm_scale` attribute"
            )
        sinks = getattr(
            module,
            "sinks",
            None,
            # attention sinks (gpt-oss): a per-head logit joined to every softmax, passed to sdpa
        )
        self.sdpa_extra = {"sinks": sinks} if sinks is not None else {}
        self.n_heads, self.n_kv_heads = head_counts(module)
        declared = getattr(module, "head_dim", None)
        self.fused = first_of(
            module, FUSED_QKV
        )  # one projection of [queries | keys | values] (Phi-3, Spark)
        self.out_proj = first_of(
            module, OUT_PROJ
        )  # o_proj; Phi names it dense, LFM2 out_proj
        if self.out_proj is None:
            raise ValueError("staged_gqa: the attention has no o_proj / dense")
        first = self.fused if self.fused is not None else module.q_proj
        self.head_dim = (
            int(declared)
            if isinstance(declared, int) and declared > 0
            else self._width(first) // self.n_heads
        )
        self.rope = has_rope(module)
        self.mrope = has_mrope(module)
        self.q_norm = first_of(
            module, [p[0] for p in PRE_NORM_PAIRS]
        )  # a shared-KV layer norms its queries only
        self.k_norm = first_of(module, [p[1] for p in PRE_NORM_PAIRS])
        for name, norm in (("q_norm", self.q_norm), ("k_norm", self.k_norm)):
            shape = getattr(getattr(norm, "weight", None), "shape", ())
            if shape and shape != (self.head_dim,):
                # OLMo3, for example, normalizes the merged heads before the
                # reshape. This block only implements norms over each head.
                # SlidingWindowAttention also constructs us outside bind's
                # native self-check, so reject the layout before stacking rows.
                raise ValueError(f"staged_gqa: {name} is not a per-head norm")
        self.post = all(getattr(module, n, None) is not None for n in POST_NORMS)
        self.v_norm = getattr(module, VALUE_NORM, None)
        self.k_eq_v = getattr(module, "v_proj", None) is None and bool(
            getattr(module, "use_k_eq_v", False)
        )
        self.shared_only = (
            self.fused is None and getattr(module, "k_proj", None) is None
        )
        self.tuple_call = (
            "shared_kv" in inspect.signature(type(module).__call__).parameters
        )
        if self.shared_only and not self.tuple_call:
            raise ValueError("a layer without k_proj must take shared_kv")
        if (
            self.fused is None
            and getattr(module, "v_proj", None) is None
            and not (self.k_eq_v or self.shared_only)
        ):
            raise ValueError("no v_proj, and neither use_k_eq_v nor a shared-KV layer")
        self.gate = next(
            (g for g in GATES if getattr(module, g, None) is not None), None
        )
        self.sub_norm = getattr(module, SUB_NORM, None)
        self.gate_activation = gate_activation
        if self.gate is not None:
            width = self._width(getattr(module, self.gate))
            if width not in (self.n_heads, self.n_heads * self.head_dim):
                raise ValueError(
                    f"staged_gqa: {self.gate} is {width} wide, neither one per head nor the merged heads"
                )
            self.per_head_gate = width == self.n_heads
            self._act = dict(GATE_ACTIVATIONS)[gate_activation or "sigmoid"]

    @staticmethod
    def _width(linear: Any) -> int:
        """Output features of a (possibly quantized) linear."""
        declared = getattr(linear, "out_features", None)
        return (
            int(declared) if isinstance(declared, int) else int(linear.weight.shape[0])
        )

    def probe_kwargs(self, x: Any) -> dict:
        """Keywords the bind probe passes to both the block and the module (a shared-KV layer is called with the keys and values to read)."""
        if not self.shared_only:
            return {}
        shape = (x.shape[0], self.n_kv_heads, x.shape[1], self.head_dim)
        keys = mx.random.normal(shape, key=mx.random.key(5)).astype(x.dtype)
        return {"shared_kv": (keys, keys * 0.5), "offset": 0}

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        probe = cls(module, index)
        if probe.gate is None:
            return probe
        # the gate activation is not readable from the module: the one that reproduces it on a fixed input
        from .registry import projection_input

        width, dtype = projection_input(
            probe.fused if probe.fused is not None else module.q_proj
        )
        x = mx.random.normal((1, 5, width), key=mx.random.key(1)).astype(dtype)
        kw = probe.probe_kwargs(x)
        want = module(x, None, None, **kw)
        want = want[0] if isinstance(want, tuple) else want
        scale = (
            float(cast(float, mx.max(mx.abs(want.astype(mx.float32))).item())) or 1.0
        )
        reasons = []
        for name, _ in GATE_ACTIVATIONS:
            made = cls(module, index, name)
            got = made.native(x, None, None, **kw)
            got = got[0] if isinstance(got, tuple) else got
            err = (
                float(
                    cast(
                        float,
                        mx.max(
                            mx.abs(got.astype(mx.float32) - want.astype(mx.float32))
                        ).item(),
                    )
                )
                / scale
            )
            if err <= 1e-3:
                return made
            reasons.append(f"{name} {err:.1e}")
        raise ValueError(
            "staged_gqa: no gate activation reproduces the module ("
            + ", ".join(reasons)
            + ")"
        )

    def _rope(self, t: mx.array, offset: Any, position_ids: Any) -> mx.array:
        if position_ids is not None:
            return cast(mx.array, self.rope(t, offset, position_ids))
        return cast(mx.array, self.rope(t, offset=offset))

    def _mrope_apply(
        self,
        q: mx.array,
        k: mx.array,
        offsets: Any,
        position_ids: Any,
        position_embeddings: Any,
    ) -> tuple[mx.array, mx.array]:
        """The multimodal rotary on q and k together, as the module does it: the precomputed (cos, sin) when the model passed them, else the rotary
        module's own ``apply_rotary`` over ``position_ids`` ([3, B, L]); without either, the positions of the cache offsets (the module's default)."""
        import sys

        if position_embeddings is not None:
            cos, sin = position_embeddings
            apply = sys.modules[
                type(self.module).__module__
            ].apply_multimodal_rotary_pos_emb
            return cast(tuple[mx.array, mx.array], apply(q, k, cos, sin))
        if position_ids is None:
            offs = (
                mx.array(offsets).reshape(1, -1, 1)
                if isinstance(offsets, list)
                else mx.array(offsets)
            )
            steps = mx.arange(q.shape[2]).reshape(1, 1, -1)
            base = offs if offs.ndim == 3 else offs.reshape(1, 1, 1)
            position_ids = mx.tile(base + steps, (3, 1, 1))
        return cast(
            tuple[mx.array, mx.array],
            self.rope.apply_rotary(
                q, k, rows_positions(position_ids, q.shape[0]), unsqueeze_dim=1
            ),
        )

    def _native_mrope(
        self,
        x: mx.array,
        mask: Any,
        cache: Any,
        position_ids: Any,
        position_embeddings: Any,
    ) -> mx.array:
        """``native`` of a multimodal-rotary attention (Qwen2-VL, Qwen3-Omni): projections, optional q / k norms, the rotary on q and k together,
        the native cache and sdpa."""
        import sys

        m = self.module
        sdpa: Any = getattr(
            sys.modules.get(type(m).__module__), "scaled_dot_product_attention", None
        )
        b, n, _ = x.shape
        d = self.head_dim
        q = m.q_proj(x).reshape(b, n, self.n_heads, d)
        k = m.k_proj(x).reshape(b, n, self.n_kv_heads, d)
        v = m.v_proj(x).reshape(b, n, self.n_kv_heads, d)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        q, k = self._mrope_apply(
            q,
            k,
            cache.offset if cache is not None else 0,
            position_ids,
            position_embeddings,
        )
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = sdpa(q, k, v, cache=cache, scale=self.scale, mask=mask, **self.sdpa_extra)
        return cast(
            mx.array, self.out_proj(out.transpose(0, 2, 1, 3).reshape(b, n, -1))
        )

    def _native_rows_mrope(
        self,
        x: mx.array,
        masks: list,
        caches: list,
        position_ids: list | None,
        position_embeddings: list | None,
    ) -> mx.array:
        """``_native_mrope`` for R decode rows stacked on the batch axis: projections, norms and the rotary once over the rows (each row's own
        positions, stacked), each row's own cache update and sdpa call once per row."""
        import sys

        m = self.module
        sdpa: Any = getattr(
            sys.modules.get(type(m).__module__), "scaled_dot_product_attention", None
        )
        r, n, _ = x.shape
        d = self.head_dim
        q = m.q_proj(x).reshape(r, n, self.n_heads, d)
        k = m.k_proj(x).reshape(r, n, self.n_kv_heads, d)
        v = m.v_proj(x).reshape(r, n, self.n_kv_heads, d)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        embeddings = None
        if position_embeddings is not None and position_embeddings[0] is not None:
            embeddings = (
                mx.concatenate([e[0] for e in position_embeddings], axis=0),
                mx.concatenate([e[1] for e in position_embeddings], axis=0),
            )
        ids = None
        if (
            embeddings is None
            and position_ids is not None
            and position_ids[0] is not None
        ):
            ids = mx.concatenate(
                list(position_ids), axis=1 if position_ids[0].ndim == 3 else 0
            )
        offs = [c.offset if c is not None else 0 for c in caches]
        q, k = self._mrope_apply(q, k, offs, ids, embeddings)
        keys, values = [], []
        for i in range(r):
            if caches[i] is not None:
                ki, vi = caches[i].update_and_fetch(k[i : i + 1], v[i : i + 1])
            else:
                ki, vi = k[i : i + 1], v[i : i + 1]
            keys.append(ki)
            values.append(vi)
        outs = [
            sdpa(
                q[i : i + 1],
                keys[i],
                values[i],
                cache=caches[i],
                scale=self.scale,
                mask=masks[i],
                **self.sdpa_extra,
            )
            for i in range(r)
        ]
        out = mx.concatenate(outs, axis=0).transpose(0, 2, 1, 3).reshape(r, n, -1)
        return cast(mx.array, self.out_proj(out))

    def native(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Any = None,
        shared_kv: Any = None,
        offset: Any = None,
        position_ids: Any = None,
        position_embeddings: Any = None,
        sliding_window: Any = None,
    ) -> Any:
        """The model's own per-row call (``module(x, mask, cache)``; ``shared_kv`` / ``offset`` and the ``(output, (keys, values),
        offset)`` return for a module of the tuple convention): the module's projections, norms, rope, native cache and sdpa."""
        if sliding_window is not None:
            raise NotImplementedError(
                "attention block: the chunked sliding-window call (no mask, no cache) is not served"
            )
        if self.mrope:
            return self._native_mrope(x, mask, cache, position_ids, position_embeddings)
        import sys

        m = self.module
        sdpa: Any = getattr(
            sys.modules.get(type(m).__module__), "scaled_dot_product_attention", None
        )
        if sdpa is None:
            from mlx_lm.models.base import scaled_dot_product_attention as sdpa

        b, n, _ = x.shape
        d = self.head_dim
        if self.fused is not None:
            nq, nkv = self.n_heads * d, self.n_kv_heads * d
            q, k, v = mx.split(self.fused(x), [nq, nq + nkv], axis=-1)
            q = q.reshape(b, n, self.n_heads, d)
        else:
            q, k, v = m.q_proj(x).reshape(b, n, self.n_heads, d), None, None
        if self.q_norm is not None:
            q = self.q_norm(q)
        if shared_kv is not None:
            k, v = (
                # the owning layer's keys and values, already normed, rotated and cached
                shared_kv
            )
        else:
            if self.fused is not None:
                k, v = (
                    cast(mx.array, k).reshape(b, n, self.n_kv_heads, d),
                    cast(mx.array, v).reshape(b, n, self.n_kv_heads, d),
                )
            else:
                k = m.k_proj(x).reshape(b, n, self.n_kv_heads, d)
                v = k if self.k_eq_v else m.v_proj(x).reshape(b, n, self.n_kv_heads, d)
            if self.tuple_call:
                offset = mx.array(cache.offset) if cache is not None else 0
            else:
                offset = cache.offset if cache is not None else 0
            if self.k_norm is not None:
                k = self.k_norm(k)
            k = k.transpose(0, 2, 1, 3)
            if self.rope is not None:
                k = self._rope(k, offset, position_ids)
            if self.post:
                k = m.key_layernorm(k)
            if self.v_norm is not None:
                v = self.v_norm(v)
            v = v.transpose(0, 2, 1, 3)
            if cache is not None:
                k, v = cache.update_and_fetch(k, v)
        q = q.transpose(0, 2, 1, 3)
        if self.rope is not None:
            q = self._rope(q, offset, position_ids)
        if self.post:
            q = m.query_layernorm(q)
        out = sdpa(q, k, v, cache=cache, scale=self.scale, mask=mask, **self.sdpa_extra)
        out = out.transpose(0, 2, 1, 3)
        if self.gate is not None:
            g = self._act(getattr(m, self.gate)(x)).astype(out.dtype)
            out = (
                out * g[..., None]
                if self.per_head_gate
                else (out.reshape(b, n, -1) * g)
            )
        out = out.reshape(b, n, -1)
        if self.sub_norm is not None:
            out = self.sub_norm(out)
        out = self.out_proj(out)
        return (out, (k, v), offset) if self.tuple_call else out

    def native_rows(
        self,
        x: mx.array,
        masks: list,
        caches: list,
        shared_kvs: list,
        offsets: list,
        position_ids: list | None = None,
        position_embeddings: list | None = None,
    ) -> Any:
        """``native`` for R decode rows stacked on the batch axis (``x`` [R, 1, D]; one entry per row in the lists): projections, norms,
        rope (one offset per row), gate and the output projection run once over the rows; the row's own cache update and sdpa call run
        once per row. Returns [R, 1, D]; the tuple convention returns ``Rows`` of per-row (keys, values) and of offsets."""
        if self.mrope:
            return self._native_rows_mrope(
                x, masks, caches, position_ids, position_embeddings
            )
        import sys

        from .rows import Rows

        m = self.module
        sdpa: Any = getattr(
            sys.modules.get(type(m).__module__), "scaled_dot_product_attention", None
        )
        if sdpa is None:
            from mlx_lm.models.base import scaled_dot_product_attention as sdpa

        r, n, _ = x.shape
        d = self.head_dim
        if self.fused is not None:
            nq, nkv = self.n_heads * d, self.n_kv_heads * d
            q, k, v = mx.split(self.fused(x), [nq, nq + nkv], axis=-1)
            q = q.reshape(r, n, self.n_heads, d)
        else:
            q, k, v = m.q_proj(x).reshape(r, n, self.n_heads, d), None, None
        if self.q_norm is not None:
            q = self.q_norm(q)
        keys: list = []
        values: list = []
        if shared_kvs[0] is not None:
            keys = [kv[0] for kv in shared_kvs]
            values = [kv[1] for kv in shared_kvs]
            offs = list(offsets)
        else:
            if self.fused is not None:
                k, v = (
                    cast(mx.array, k).reshape(r, n, self.n_kv_heads, d),
                    cast(mx.array, v).reshape(r, n, self.n_kv_heads, d),
                )
            else:
                k = m.k_proj(x).reshape(r, n, self.n_kv_heads, d)
                v = k if self.k_eq_v else m.v_proj(x).reshape(r, n, self.n_kv_heads, d)
            if self.tuple_call:
                offs = [mx.array(c.offset) if c is not None else 0 for c in caches]
            else:
                offs = [c.offset if c is not None else 0 for c in caches]
            if self.k_norm is not None:
                k = self.k_norm(k)
            k = k.transpose(0, 2, 1, 3)
            if self.rope is not None:
                k = self._rope(k, _stack_offsets(offs), None)
            if self.post:
                k = m.key_layernorm(k)
            if self.v_norm is not None:
                v = self.v_norm(v)
            v = v.transpose(0, 2, 1, 3)
            for i in range(r):
                if caches[i] is not None:
                    ki, vi = caches[i].update_and_fetch(k[i : i + 1], v[i : i + 1])
                else:
                    ki, vi = k[i : i + 1], v[i : i + 1]
                keys.append(ki)
                values.append(vi)
        q = q.transpose(0, 2, 1, 3)
        if self.rope is not None:
            q = self._rope(q, _stack_offsets(offs), None)
        if self.post:
            q = m.query_layernorm(q)
        outs = [
            sdpa(
                q[i : i + 1],
                keys[i],
                values[i],
                cache=caches[i],
                scale=self.scale,
                mask=masks[i],
                **self.sdpa_extra,
            )
            for i in range(r)
        ]
        out = mx.concatenate(outs, axis=0).transpose(0, 2, 1, 3)
        if self.gate is not None:
            g = self._act(getattr(m, self.gate)(x)).astype(out.dtype)
            out = (
                out * g[..., None]
                if self.per_head_gate
                else (out.reshape(r, n, -1) * g)
            )
        out = out.reshape(r, n, -1)
        if self.sub_norm is not None:
            out = self.sub_norm(out)
        out = self.out_proj(out)
        if not self.tuple_call:
            return out
        return out, Rows(list(zip(keys, values, strict=True))), Rows(list(offs))

    def __call__(self, x: Any, spans: Any, lane: Any, cache: Any) -> Any:
        raise NotImplementedError(
            "staged_gqa: slot-KV decode (the dense layer lists this kind as unproven)"
        )

    def kv_spec(self) -> KVSpec:
        return KVSpec("slot_ragged", self.n_kv_heads, self.head_dim)


class SharedKVAttention(StagedGQA):
    """``kv_shared_attention``: queries and output only; the keys and values are the earlier layer's (``shared_kv``)."""

    kind: ClassVar[str] = "kv_shared_attention"

    def __init__(self, module: Any, index: int = 0, gate_activation: str | None = None):
        super().__init__(module, index, gate_activation)
        if not self.shared_only:
            raise ValueError("kv_shared_attention: the layer has its own k_proj")

    def kv_spec(self) -> KVSpec:
        return KVSpec("shared", self.n_kv_heads, self.head_dim)


register("attention", StagedGQA)
register("attention", SharedKVAttention)
